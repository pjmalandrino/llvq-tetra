//! `llvq`: pull, run and serve the sealed files with Ollama's command set.
//!
//! ```text
//! llvq serve                       start the server on LLVQ_HOST (127.0.0.1:11435)
//! llvq serve --local inkling.json  also serve a model named by a local file (Inkling 2)
//! llvq serve --prefix-cache off    no prefix cache on disk (on by default on Metal and the CPU)
//! llvq serve --speculative off    greedy Inkling 2 answers one token a step (CUDA decodes several a pass by default)
//! llvq serve --speculative-sampling off   sampled Inkling 2 answers one token a step, the speculative loop kept for greedy ones
//! llvq serve --attn-q8 off        Inkling 2's attention weights in BF16 (CUDA serves int8 g64 by default, class B)
//! llvq serve --spec-rows wide      the rows kernels of Inkling 2's speculative passes (CUDA)
//! llvq serve --device-pick on      the greedy picks of Inkling 2's speculative loop on the card (CUDA)
//! llvq pull qwen3:4b               download, check size and sha256, register
//! llvq pull qwen3:4b --from FILE   register a local copy, same checks, no network
//! llvq run qwen3:4b                interactive chat; /bye leaves, /clear forgets
//! llvq run qwen3:4b "a prompt"     one answer, streamed, then exit; stdin is read when piped
//! llvq ls | ps | show | stop | rm | cp
//! ```
//!
//! `llvq serve` also serves a chat page at `/`, on the same routes.
//!
//! `LLVQ_BATCH=<sequences>[:<positions>]` puts `llvq serve` on CUDA in
//! continuous batching: up to that many requests decode together, each in a
//! slot of the model's batch config (`configs/qwen3-*-tetra-e4-4e-v9-batch.json`),
//! greedy only. Unset or `0`, requests run one after another on the served
//! config.
//!
//! The client commands talk HTTP to `LLVQ_HOST`, as Ollama's do. `ls`, `rm`,
//! `cp`, `show` and `pull` work on the store directly when no server answers.
//! `run` starts a server in the background when none answers (decision D7),
//! logging to `LLVQ_HOME/logs/server.log`.

#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use llvq_runtime::client::{Client, ClientError};
use llvq_runtime::library::{self, Backend, ModelName};
use llvq_runtime::store::{PullEvent, Store};
use serde_json::{json, Value};
use std::io::{IsTerminal, Read, Write};
use std::sync::Arc;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "llvq", about = "Run the sealed LLVQ files with Ollama's commands and API", disable_version_flag = true)]
struct Cli {
    /// Print the version and the commit.
    #[arg(short = 'v', long = "version")]
    version: bool,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

// The command line is parsed once a process: the size of its largest variant (`serve`, every option a string) costs
// nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Cmd {
    /// Start the server on LLVQ_HOST.
    Serve {
        /// Register a model served from local files (Inkling 2), named by a
        /// small JSON file; see llvq-runtime/README.md. Repeatable.
        #[arg(long)]
        local: Vec<std::path::PathBuf>,
        /// Save the cache after a long static block (system prompt and tools)
        /// to disk, and load it for a prompt that starts with the same tokens:
        /// on or off. Default: on for Metal and the CPU, off on CUDA. Inkling 2.
        #[arg(long = "prefix-cache", value_name = "on|off")]
        prefix_cache: Option<String>,
        /// The disk cap of the prefix cache, least recently used files removed
        /// first: bytes, or K, M, G, T (binary). Default 4G.
        #[arg(long = "prefix-cache-max", value_name = "SIZE")]
        prefix_cache_max: Option<String>,
        /// Inkling 2: the sliding layers score every key their slot holds
        /// (full, the default) or the keys of their window only (narrow, class
        /// B, Metal under the fused stack only). Hidden: not served.
        #[arg(long = "attn-window", value_name = "full|narrow", hide = true)]
        attn_window: Option<String>,
        /// Inkling 2 on CUDA: decode greedy answers (temperature 0) several
        /// tokens a pass, drafted by the block drafter and by copies of the
        /// prompt, each verified, the tokens those of one step a token. Needs
        /// the drafter's files in the local file: "mtp" and "mtp_config" for
        /// the block drafter, or "drafter": "dflash2" with "dflash2" and
        /// "dflash2_config". Default: on where the
        /// load can (CUDA, fused stack, the drafter named), else the plain
        /// loop with the reason in the log. Asked on, refused by name where
        /// it cannot run.
        #[arg(long = "speculative", value_name = "on|off")]
        speculative: Option<String>,
        /// Inkling 2, where the speculative loop is on: decode answers at a
        /// temperature above zero several tokens a pass too, by speculative
        /// sampling (drafts drawn from the drafter, accepted with probability
        /// min(1, p/q)): the answers follow the distribution of one token a
        /// step, not its tokens for a seed. Default on; off samples one token
        /// a step. Asked on with --speculative off, or on a build other than
        /// CUDA, refused; off is accepted on every build.
        #[arg(long = "speculative-sampling", value_name = "on|off")]
        speculative_sampling: Option<String>,
        /// Inkling 2 on CUDA, fused stack: the attention weights in int8 g64
        /// (on) or BF16 (off). int8 is not bit for bit with BF16 (class B).
        /// Default: on where the int8 kernels are (CUDA, fused stack), BF16
        /// elsewhere. Asked on, refused by name on a load without them.
        #[arg(long = "attn-q8", value_name = "on|off")]
        attn_q8: Option<String>,
        /// Inkling 2 on CUDA, fused stack: the phase 1 levers of the decode
        /// step, none or five (gate1, msghoist, top8, bf16w, rotreg), each
        /// meant to keep every bit. Default none.
        #[arg(long = "p1", value_name = "none|five")]
        p1: Option<String>,
        /// Inkling 2 on CUDA, speculative: the rows kernels that verify the
        /// drafts, wide or shared (each expert of the rows read once). Both
        /// keep the tokens of one step a token. Default: the served form,
        /// named in the load's log.
        #[arg(long = "spec-rows", value_name = "wide|shared")]
        spec_rows: Option<String>,
        /// Inkling 2 on CUDA, speculative: each greedy pick taken on the
        /// card, one index a row read back instead of the row of logits (on),
        /// or on the host (off). The same tokens. Answers at a temperature
        /// above zero read their rows on the host whatever this says.
        /// Default: the served form, named in the load's log.
        #[arg(long = "device-pick", value_name = "on|off")]
        device_pick: Option<String>,
        /// Inkling 2 on CUDA, speculative: the auto rule that chooses the
        /// drafts a pass verifies, tuned (the published rule) or steady (the
        /// same, a plain step priced after the step that follows the prompt).
        /// Both keep the tokens. Default: the served rule, named in the log.
        #[arg(long = "spec-rule", value_name = "tuned|steady")]
        spec_rule: Option<String>,
        /// Inkling 2 on CUDA, speculative: the commit of each verify pass in
        /// one launch (on) or in one launch a convolution ring (off). The
        /// same copies, the same tokens. Default on (served).
        #[arg(long = "fused-commit", value_name = "on|off")]
        fused_commit: Option<String>,
        /// Inkling 2 on CUDA, speculative: the two pack launches of the wide
        /// attention rows folded away (on) or run (off). The same values, the
        /// same tokens. Default off.
        #[arg(long = "fold-packs", value_name = "on|off")]
        fold_packs: Option<String>,
        /// Check the command line and load nothing: the options parsed and resolved by the server's own functions
        /// for a load on this build (cuda, metal or cpu) under the fused stack with a drafter named, the resolved
        /// line printed, exit 0; a refusal exits non-zero. For a card job's dry run on another machine. Hidden.
        #[arg(long = "check-args", value_name = "cuda|metal|cpu", hide = true)]
        check_args: Option<String>,
        /// Inkling 2 on CUDA, speculative sampling: log the host time of
        /// each phase of the sampled passes, a line an answer (on). The
        /// tokens do not change. Default off.
        #[arg(long = "sampled-phases", value_name = "on|off")]
        sampled_phases: Option<String>,
        /// Inkling 2 on CUDA, speculative sampling: draw the head's q on the
        /// card (card), or on the host (host); check runs the card's draw
        /// and replays it on the host. The same distribution, another draft
        /// for a seed. Default host.
        #[arg(long = "sampled-head-q", value_name = "host|card|check")]
        sampled_head_q: Option<String>,
        /// Inkling 2 on CUDA, speculative sampling: decide the acceptance
        /// tests from the card's sums of the rows where they decide them, at
        /// top_p 1 or more (card); check decides on both and refuses a
        /// difference. The same tokens for a seed. Default host.
        #[arg(long = "sampled-row-p", value_name = "host|card|check")]
        sampled_row_p: Option<String>,
        /// Inkling 2 on CUDA, speculative sampling: decide each pass and
        /// draw its token on the card at top_p 1 or more, no row of logits
        /// read back (card); check also replays every draw on the host and
        /// refuses a difference. The same distribution, another answer for a
        /// seed. Default host.
        #[arg(long = "sampled-draw", value_name = "host|card|check")]
        sampled_draw: Option<String>,
        /// Inkling 2 on CUDA, speculative sampling: the auto rule's fixed
        /// prices of a rows pass of 2 to 8 rows and of one draft, in plain
        /// steps (v2,...,v8,draft), or card for the table measured on the
        /// L40S. Never measured: a seed gives the same answer on every run.
        /// Default card.
        #[arg(long = "sampled-costs", value_name = "card|v2,...,v8,draft")]
        sampled_costs: Option<String>,
        /// Inkling 2 on CUDA, speculative: the most rows one verify pass
        /// holds, 8 or 16 (a pass of 9 to 16 rows runs the 16-row kernels,
        /// greedy answers only). Each row is the one-row step's, the same
        /// tokens. Default 8.
        #[arg(long = "rows-max", value_name = "8|16")]
        rows_max: Option<String>,
        /// Inkling 2: the glue's float sums in the served chain order
        /// (chain). The tree order is inkrun's measurement mode (class B,
        /// dropped on the L4), refused here. Default chain.
        #[arg(long = "glue-sums", value_name = "chain|tree")]
        glue_sums: Option<String>,
        /// Inkling 2 on CUDA, int8 attention: its kernels four weight rows
        /// a warp (on) or today's (off), the one-row step and the rows of a
        /// pass. The same values, the same tokens. Default on, off beside
        /// --rows-max 16 or --fold-packs on.
        #[arg(long = "attn-quad", value_name = "on|off")]
        attn_quad: Option<String>,
        /// Inkling 2 on CUDA: each routed expert decoded once for the slots
        /// naming it (on), in the one-row step and in the wide rows passes,
        /// or today's kernels (off). The same values, the same tokens.
        /// Default on, off beside --rows-max 16 or --spec-rows shared.
        #[arg(long = "experts-lead", value_name = "on|off")]
        experts_lead: Option<String>,
        /// Inkling 2 on Metal, fused stack: with --speculative on, the
        /// copy-only loop (copy-gate): drafts copied from the context behind
        /// the copy gate, verified by the rows kernels, no head drafter. The
        /// tokens of one step a token, greedy answers only. Off by default;
        /// refused by name on another build.
        #[arg(long = "spec-draft", value_name = "none|copy-gate")]
        spec_draft: Option<String>,
    },
    /// Download a model of the library, check its size and sha256, register it.
    Pull {
        model: String,
        /// Register a local copy of the sealed file instead, with the same checks.
        #[arg(long)]
        from: Option<std::path::PathBuf>,
    },
    /// Chat with a model, or answer one prompt and exit.
    Run {
        model: String,
        /// The prompt; without it, an interactive chat (or stdin, when piped).
        prompt: Vec<String>,
        /// Let the model reason out loud before it answers.
        #[arg(long)]
        think: bool,
        /// Print the counts and timings of each answer.
        #[arg(long)]
        verbose: bool,
        /// Sampling temperature; 0 is greedy. Default: the server's.
        #[arg(long)]
        temperature: Option<f32>,
        /// How long the model stays loaded after the last answer, e.g. 5m.
        #[arg(long)]
        keepalive: Option<String>,
    },
    /// List the models in the store.
    #[command(alias = "list")]
    Ls,
    /// List the loaded models.
    Ps,
    /// Show a model's manifest and served configs.
    Show { model: String },
    /// Unload a model.
    Stop { model: String },
    /// Remove models from the store.
    Rm { models: Vec<String> },
    /// Copy a model to a second name.
    Cp { source: String, destination: String },
}

fn name(s: &str) -> anyhow::Result<ModelName> {
    ModelName::parse(s).map_err(anyhow::Error::msg)
}

fn human(bytes: u64) -> String {
    let b = bytes as f64;
    match b {
        b if b >= 1e9 => format!("{:.1} GB", b / 1e9),
        b if b >= 1e6 => format!("{:.0} MB", b / 1e6),
        b if b >= 1e3 => format!("{:.0} KB", b / 1e3),
        _ => format!("{bytes} B"),
    }
}

fn ago(secs: u64) -> String {
    let d = llvq_runtime::store::now_secs().saturating_sub(secs);
    match d {
        0..=59 => "seconds ago".into(),
        60..=3599 => format!("{} minutes ago", d / 60),
        3600..=86_399 => format!("{} hours ago", d / 3600),
        _ => format!("{} days ago", d / 86_400),
    }
}

/// One progress line on stderr, rewritten in place, with the rate since the
/// first progress event of this pull (a resumed file counts from where it
/// resumed).
fn progress(e: &PullEvent) {
    thread_local!(static FIRST: std::cell::Cell<Option<(std::time::Instant, u64)>> = const { std::cell::Cell::new(None) });
    match e {
        PullEvent::Status(s) => eprintln!("\r\x1b[K{s}"),
        PullEvent::Progress { digest, total, completed } => {
            let pct = match *total {
                0 => 100.0,
                t => *completed as f64 * 100.0 / t as f64,
            };
            let (t0, from) = FIRST.with(|f| {
                let first = f.get().unwrap_or((std::time::Instant::now(), *completed));
                f.set(Some(first));
                first
            });
            let secs = t0.elapsed().as_secs_f64();
            let rate = match secs > 0.5 {
                true => format!(", {}/s", human((completed.saturating_sub(from) as f64 / secs) as u64)),
                false => String::new(),
            };
            eprint!(
                "\r\x1b[Kpulling {}… {pct:3.0}% {} / {}{rate}",
                &digest[7..digest.len().min(19)],
                human(*completed),
                human(*total)
            );
            let _ = std::io::stderr().flush();
        }
    }
}

fn status_to_event(v: &Value) -> PullEvent {
    match (v.get("digest").and_then(Value::as_str), v.get("total").and_then(Value::as_u64)) {
        (Some(d), Some(t)) => PullEvent::Progress {
            digest: d.to_string(),
            total: t,
            completed: v.get("completed").and_then(Value::as_u64).unwrap_or(0),
        },
        _ => PullEvent::Status(v.get("status").and_then(Value::as_str).unwrap_or("").to_string()),
    }
}

fn entry(n: &ModelName) -> anyhow::Result<&'static library::Entry> {
    library::find(n).ok_or_else(|| {
        let known: Vec<String> = library::available().map(|e| e.model_name().to_string()).collect();
        anyhow::anyhow!("{n} is not in the llvq library, which pulls {}", known.join(", "))
    })
}

fn pull(client: &Client, model: &str, from: Option<std::path::PathBuf>) -> anyhow::Result<()> {
    let n = name(model)?;
    let e = entry(&n)?;
    if let Some(file) = from {
        Store::from_env()?.import(&n, e, &file, &mut |ev| progress(&ev))?;
        return Ok(());
    }
    if client.alive() {
        return client.stream("/api/pull", &json!({ "model": n.to_string() }), &mut |v| {
            progress(&status_to_event(v));
            Ok(())
        });
    }
    Store::from_env()?.pull(&n, e, &llvq_runtime::store::hub_endpoint(), &mut |ev| progress(&ev))?;
    Ok(())
}

fn ls(client: &Client) -> anyhow::Result<()> {
    let rows: Vec<(String, String, u64, String)> = match client.alive() {
        true => client
            .get("/api/tags")?
            .get("models")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|m| {
                let s = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                let size = m.get("size").and_then(Value::as_u64).unwrap_or(0);
                // `2026-11-06T18:00:19.000000000Z` as `2026-11-06 18:00 UTC`.
                let at = s("modified_at");
                let when = match at.len() >= 16 {
                    true => format!("{} {} UTC", &at[..10], &at[11..16]),
                    false => at,
                };
                (s("name"), s("digest"), size, when)
            })
            .collect(),
        false => Store::from_env()?
            .list()?
            .into_iter()
            .map(|(n, m)| (n.to_string(), m.sha256.clone(), m.size, ago(m.modified_at)))
            .collect(),
    };
    println!("{:<24} {:<14} {:<10} MODIFIED", "NAME", "ID", "SIZE");
    for (n, d, size, when) in rows {
        println!("{:<24} {:<14} {:<10} {when}", n, &d[..d.len().min(12)], human(size));
    }
    Ok(())
}

fn ps(client: &Client) -> anyhow::Result<()> {
    anyhow::ensure!(client.alive(), "no llvq server answers at {}; start one with `llvq serve`", client.base());
    let v = client.get("/api/ps")?;
    println!("{:<20} {:<10} {:<10} {:<10} {:<34} {:<6} UNTIL", "NAME", "SIZE", "STATE", "BACKEND", "CONFIG", "QUEUE");
    for m in v.get("models").and_then(Value::as_array).cloned().unwrap_or_default() {
        let s = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let l = m.get("llvq").cloned().unwrap_or(Value::Null);
        let ls = |k: &str| l.get(k).and_then(Value::as_str).unwrap_or("-").to_string();
        println!(
            "{:<20} {:<10} {:<10} {:<10} {:<34} {:<6} {}",
            s("name"),
            human(m.get("size").and_then(Value::as_u64).unwrap_or(0)),
            ls("state"),
            ls("backend"),
            ls("config"),
            l.get("queue").and_then(Value::as_u64).unwrap_or(0),
            s("expires_at")
        );
        if let Some(e) = l.get("error").and_then(Value::as_str) {
            println!("  {e}");
        }
    }
    Ok(())
}

fn show(client: &Client, model: &str) -> anyhow::Result<()> {
    let n = name(model)?;
    let v = match client.alive() {
        true => client.send("POST", "/api/show", &json!({ "model": n.to_string() }))?,
        false => {
            let m = Store::from_env()?.get(&n)?.ok_or_else(|| anyhow::anyhow!("model '{n}' not found"))?;
            let served = library::served_configs(&m.configs, &m.sha256);
            json!({ "details": { "family": m.family, "parameter_size": m.parameter_size,
                                  "quantization_level": format!("Tetra {} b/param", m.bits_per_param) },
                    "llvq": { "repo": m.repo, "revision": m.revision, "file": m.file, "sha256": m.sha256,
                              "config_cuda": served.cuda, "config_metal": served.metal,
                              "config_cpu": served.cpu,
                              "backend": Backend::of_build().label() } })
        }
    };
    let d = &v["details"];
    let l = &v["llvq"];
    let s = |x: &Value| x.as_str().unwrap_or("-").to_string();
    println!("  Model");
    println!("    architecture        {}", s(&d["family"]));
    println!("    parameters          {}", s(&d["parameter_size"]));
    println!("    quantization        {}", s(&d["quantization_level"]));
    println!("  Source");
    println!("    repository          {}", s(&l["repo"]));
    println!("    revision            {}", s(&l["revision"]));
    println!("    file                {}", s(&l["file"]));
    println!("    sha256              {}", s(&l["sha256"]));
    println!("  Served");
    println!("    config on cuda      {}", s(&l["config_cuda"]));
    println!("    config on metal     {}", s(&l["config_metal"]));
    println!("    config on cpu       {}", s(&l["config_cpu"]));
    println!("    this build serves   {}", s(&l["backend"]));
    Ok(())
}

fn stop(client: &Client, model: &str) -> anyhow::Result<()> {
    let n = name(model)?;
    anyhow::ensure!(client.alive(), "no llvq server answers at {}, so no model is loaded", client.base());
    client.send("POST", "/api/generate", &json!({ "model": n.to_string(), "keep_alive": 0, "stream": false }))?;
    Ok(())
}

fn rm(client: &Client, models: &[String]) -> anyhow::Result<()> {
    let alive = client.alive();
    for m in models {
        let n = name(m)?;
        let found = match alive {
            true => match client.send("DELETE", "/api/delete", &json!({ "model": n.to_string() })) {
                Ok(_) => true,
                Err(ClientError::Status(404, _)) => false,
                Err(e) => return Err(e.into()),
            },
            false => Store::from_env()?.remove(&n)?,
        };
        anyhow::ensure!(found, "model '{n}' not found");
        println!("deleted '{n}'");
    }
    Ok(())
}

fn cp(client: &Client, src: &str, dst: &str) -> anyhow::Result<()> {
    let (a, b) = (name(src)?, name(dst)?);
    let found = match client.alive() {
        true => match client.send("POST", "/api/copy", &json!({ "source": a.to_string(), "destination": b.to_string() })) {
            Ok(_) => true,
            Err(ClientError::Status(404, _)) => false,
            Err(e) => return Err(e.into()),
        },
        false => Store::from_env()?.copy(&a, &b)?,
    };
    anyhow::ensure!(found, "model '{a}' not found");
    println!("copied '{a}' to '{b}'");
    Ok(())
}

/// Decision D7: a `run` with no server starts one in the background.
fn ensure_server(client: &Client) -> anyhow::Result<()> {
    if client.alive() {
        return Ok(());
    }
    let store = Store::from_env()?;
    let logs = store.root().join("logs");
    std::fs::create_dir_all(&logs)?;
    let log = logs.join("server.log");
    let out = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
    eprintln!("starting llvq serve in the background (log: {})", log.display());
    // On Windows the child gets no console and its own process group, so it
    // outlives the terminal `run` was typed in; unchanged on Unix.
    llvq_platform::process::detach(&mut std::process::Command::new(std::env::current_exe()?))
        .arg("serve")
        .stdin(std::process::Stdio::null())
        .stdout(out.try_clone()?)
        .stderr(out)
        .spawn()?;
    for _ in 0..100 {
        if client.alive() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    anyhow::bail!("the server did not answer within 10 s; see {}", log.display())
}

struct RunOpts {
    think: bool,
    verbose: bool,
    temperature: Option<f32>,
    keepalive: Option<String>,
}

/// One chat turn through `/api/chat`, streamed to stdout. Returns the answer.
fn turn(client: &Client, model: &str, history: &[Value], o: &RunOpts) -> anyhow::Result<String> {
    let mut body = json!({ "model": model, "messages": history, "stream": true, "think": o.think });
    if let Some(t) = o.temperature {
        body["options"] = json!({ "temperature": t });
    }
    if let Some(k) = &o.keepalive {
        body["keep_alive"] = json!(k);
    }
    let mut answer = String::new();
    let mut thinking = false;
    let mut done = false;
    let mut out = std::io::stdout();
    let streamed = client.stream("/api/chat", &body, &mut |v| {
        let m = &v["message"];
        if let Some(t) = m.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
            if !thinking {
                writeln!(out, "\x1b[2mThinking...")?;
                thinking = true;
            }
            write!(out, "{t}")?;
        }
        if let Some(c) = m.get("content").and_then(Value::as_str).filter(|c| !c.is_empty()) {
            if thinking {
                write!(out, "\n...done thinking.\x1b[0m\n\n")?;
                thinking = false;
            }
            write!(out, "{c}")?;
            answer.push_str(c);
        }
        out.flush()?;
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            done = true;
            if thinking {
                write!(out, "\x1b[0m")?;
            }
            writeln!(out)?;
            if let Some(w) = v.get("warnings").and_then(Value::as_array) {
                for w in w {
                    eprintln!("warning: {}", w.as_str().unwrap_or(""));
                }
            }
            if o.verbose {
                let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
                let rate = |c: u64, ns: u64| c as f64 / (ns as f64 / 1e9).max(1e-9);
                eprintln!(
                    "\nprompt: {} tokens ({} cached) in {:.2} s\nanswer: {} tokens in {:.2} s, {:.1} tok/s \
                     (this client's rate, not a measurement)\nend: {}",
                    n("prompt_eval_count"),
                    n("prompt_eval_cached_count"),
                    n("prompt_eval_duration") as f64 / 1e9,
                    n("eval_count"),
                    n("eval_duration") as f64 / 1e9,
                    rate(n("eval_count"), n("eval_duration")),
                    v.get("done_reason").and_then(Value::as_str).unwrap_or("")
                );
            }
        }
        Ok(())
    });
    // A stream that fails or ends inside the reasoning leaves the terminal
    // dim: reset it before either error goes out.
    if thinking && !done {
        let _ = writeln!(out, "\x1b[0m");
        let _ = out.flush();
    }
    streamed?;
    // A stream that ends without `done` was cut: the text so far is not the
    // answer, and the history must not keep it as one.
    anyhow::ensure!(done, "the stream ended before the end of the answer");
    Ok(answer)
}

fn run(client: &Client, model: &str, prompt: Vec<String>, o: RunOpts) -> anyhow::Result<()> {
    let n = name(model)?;
    ensure_server(client)?;
    let model = n.to_string();
    let shown = client.send("POST", "/api/show", &json!({ "model": model }));
    if let Ok(v) = &shown {
        let l = &v["llvq"];
        if let Some(h) = library::first_start_hint(l["backend"].as_str().unwrap_or(""), l["config_cuda"].as_str().unwrap_or("")) {
            eprintln!("{h}");
        }
    }
    if let Err(ClientError::Status(404, _)) = shown {
        entry(&n)?;
        eprintln!("{model} is not in the store; pulling it");
        client.stream("/api/pull", &json!({ "model": model }), &mut |v| {
            progress(&status_to_event(v));
            Ok(())
        })?;
    }
    let mut text = prompt.join(" ");
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        let mut piped = String::new();
        stdin.lock().read_to_string(&mut piped)?;
        if !piped.trim().is_empty() {
            text = match text.is_empty() {
                true => piped,
                false => format!("{text}\n\n{piped}"),
            };
        }
    }
    if !text.trim().is_empty() {
        turn(client, &model, &[json!({ "role": "user", "content": text })], &o)?;
        return Ok(());
    }
    let err = std::io::stderr();
    eprint!("{}", llvq_runtime::banner::banner(llvq_runtime::banner::wants_color(err.is_terminal() && llvq_platform::console::ansi_ok(llvq_platform::console::Stream::Stderr))));
    eprint!("loading {model}… ");
    let t0 = std::time::Instant::now();
    let mut load = json!({ "model": model, "stream": false });
    if let Some(k) = &o.keepalive {
        load["keep_alive"] = json!(k);
    }
    client.send("POST", "/api/generate", &load)?;
    eprintln!("{:.1} s", t0.elapsed().as_secs_f64());
    eprintln!("/bye leaves, /clear forgets the conversation\n");
    let mut history: Vec<Value> = Vec::new();
    let mut line = String::new();
    loop {
        print!(">>> ");
        std::io::stdout().flush()?;
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            println!();
            return Ok(());
        }
        let msg = line.trim();
        match msg {
            "" => continue,
            "/bye" | "/exit" => return Ok(()),
            "/clear" | "/reset" => {
                history.clear();
                eprintln!("conversation cleared\n");
                continue;
            }
            "/?" | "/help" => {
                eprintln!("/bye leaves, /clear forgets the conversation\n");
                continue;
            }
            _ => {}
        }
        history.push(json!({ "role": "user", "content": msg }));
        match turn(client, &model, &history, &o) {
            Ok(a) => {
                history.push(json!({ "role": "assistant", "content": a }));
                println!();
            }
            Err(e) => {
                history.pop();
                eprintln!("error: {e:#}\n");
            }
        }
    }
}

/// The Inkling 2 options of `llvq serve`, parsed and checked against the build by the one function every door
/// shares (`llvq_llm::inkling::options::InkOptions::of`, its refusals tested there and below).
fn ink_settings(ink: &llvq_runtime::inkling::Asked, backend: Backend) -> anyhow::Result<llvq_runtime::inkling::InkOptions> {
    llvq_runtime::inkling::InkOptions::of(ink, backend.build()).map_err(anyhow::Error::msg)
}

/// `llvq serve --check-args BUILD`: the command line through the parsers and the resolution `serve` runs, for a load
/// on BUILD under the fused stack with a drafter named, and nothing loaded, bound or read from disk. The resolved
/// line, or the first refusal.
fn check_serve_args(
    local: &[std::path::PathBuf],
    prefix_cache: Option<&str>,
    prefix_cache_max: Option<&str>,
    ink: &llvq_runtime::inkling::Asked,
    build: &str,
) -> anyhow::Result<String> {
    use llvq_runtime::prefix;
    let backend = match build {
        "cuda" => Backend::Cuda,
        "metal" => Backend::Metal,
        "cpu" => Backend::Cpu,
        o => anyhow::bail!("--check-args {o:?}: cuda, metal or cpu"),
    };
    let opts = ink_settings(ink, backend)?;
    let r = opts.resolve(llvq_llm::inkling::options::Door::Serve, backend.build(), true).map_err(anyhow::Error::msg)?;
    prefix_cache.map(prefix::parse_switch).transpose().map_err(anyhow::Error::msg)?;
    prefix_cache_max.map(prefix::parse_size).transpose().map_err(anyhow::Error::msg)?;
    Ok(format!(
        "llvq serve --check-args {}: the arguments parse, {} local file(s), nothing loaded; {}",
        backend.label(),
        local.len(),
        r.line()
    ))
}

fn serve(local: &[std::path::PathBuf], prefix_cache: Option<&str>, prefix_cache_max: Option<&str>, ink: llvq_runtime::inkling::Asked) -> anyhow::Result<()> {
    use llvq_runtime::prefix;
    // Windows only: out of power throttling, which slows a process with no foreground window, as the server
    // `run` starts in the background is. Nothing on Unix.
    if let llvq_platform::process::Throttle::Failed(e) = llvq_platform::process::keep_full_speed() {
        eprintln!("llvq: the server may be slowed by Windows' power throttling: {e}");
    }
    let ink = ink_settings(&ink, Backend::of_build())?;
    let enabled = prefix_cache.map(prefix::parse_switch).transpose().map_err(anyhow::Error::msg)?;
    let max_bytes = match prefix_cache_max {
        Some(v) => prefix::parse_size(v).map_err(anyhow::Error::msg)?,
        None => prefix::DEFAULT_MAX_BYTES,
    };
    prefix::set_options(prefix::Options { enabled, max_bytes });
    let host = llvq_runtime::client::host();
    let store = Arc::new(Store::from_env()?);
    for p in local {
        let (name, _) = llvq_runtime::inkling::register(&store, p)?;
        eprintln!("llvq: {name} registered from {}", p.display());
    }
    let models = llvq_runtime::engine::Models::from_env(store.clone(), Arc::new(llvq_runtime::engine::DeviceLoader { ink }))?;
    let state = llvq_runtime::api::AppState::new(Arc::new(models), llvq_runtime::store::hub_endpoint());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&host)
            .await
            .map_err(|e| anyhow::anyhow!("binding {host}: {e}"))?;
        let err = std::io::stderr();
        eprint!("{}", llvq_runtime::banner::banner(llvq_runtime::banner::wants_color(err.is_terminal() && llvq_platform::console::ansi_ok(llvq_platform::console::Stream::Stderr))));
        eprintln!(
            "llvq {} ({}) serving on http://{host}, backend {}, store {}",
            env!("CARGO_PKG_VERSION"),
            env!("LLVQ_BUILD_COMMIT"),
            Backend::of_build().label(),
            store.root().display()
        );
        eprintln!("chat in the browser: http://{}/", host.replace("0.0.0.0", "127.0.0.1"));
        llvq_runtime::api::serve(listener, state).await
    })
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if cli.version {
        println!("llvq version {} ({})", env!("CARGO_PKG_VERSION"), env!("LLVQ_BUILD_COMMIT"));
        return Ok(());
    }
    let client = Client::from_env();
    match cli.cmd {
        None => {
            use clap::CommandFactory;
            Cli::command().print_help()?;
            Ok(())
        }
        Some(Cmd::Serve {
            local,
            prefix_cache,
            prefix_cache_max,
            attn_window,
            speculative,
            speculative_sampling,
            attn_q8,
            p1,
            spec_rows,
            device_pick,
            spec_rule,
            fused_commit,
            fold_packs,
            rows_max,
            check_args,
            sampled_phases,
            sampled_head_q,
            sampled_row_p,
            sampled_draw,
            sampled_costs,
            glue_sums,
            attn_quad,
            experts_lead,
            spec_draft,
        }) => {
            let asked = llvq_runtime::inkling::Asked {
                attn_window,
                speculative,
                speculative_sampling,
                attn_q8,
                p1,
                spec_rows,
                device_pick,
                spec_rule,
                fused_commit,
                fold_packs,
                rows_max,
                sampled_phases,
                sampled_head_q,
                sampled_row_p,
                sampled_draw,
                sampled_costs,
                glue_sums,
                attn_quad,
                experts_lead,
                spec_draft,
            };
            match check_args {
                Some(build) => {
                    println!("{}", check_serve_args(&local, prefix_cache.as_deref(), prefix_cache_max.as_deref(), &asked, &build)?);
                    Ok(())
                }
                None => serve(&local, prefix_cache.as_deref(), prefix_cache_max.as_deref(), asked),
            }
        }
        Some(Cmd::Pull { model, from }) => pull(&client, &model, from),
        Some(Cmd::Run { model, prompt, think, verbose, temperature, keepalive }) => {
            run(&client, &model, prompt, RunOpts { think, verbose, temperature, keepalive })
        }
        Some(Cmd::Ls) => ls(&client),
        Some(Cmd::Ps) => ps(&client),
        Some(Cmd::Show { model }) => show(&client, &model),
        Some(Cmd::Stop { model }) => stop(&client, &model),
        Some(Cmd::Rm { models }) => rm(&client, &models),
        Some(Cmd::Cp { source, destination }) => cp(&client, &source, &destination),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    /// A server that answers one request with `body` as NDJSON, then closes.
    fn one_answer(body: &'static str) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            let mut r = std::io::BufReader::new(s.try_clone().unwrap());
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut req = vec![0u8; len];
            r.read_exact(&mut req).unwrap();
            let mut s = s;
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n{body}").unwrap();
        });
        addr
    }

    /// A stream that ends without `done` is a failed turn: the text so far is
    /// not a whole answer. `llvq run` used to keep it as one.
    #[test]
    fn a_turn_whose_stream_ends_without_done_fails() {
        let o = RunOpts { think: false, verbose: false, temperature: None, keepalive: None };
        let c = Client::new(&one_answer("{\"message\": {\"content\": \"half\"}, \"done\": false}\n"));
        let e = turn(&c, "tiny:test", &[], &o).expect_err("a cut stream read as a whole answer");
        assert!(format!("{e:#}").contains("before the end of the answer"), "{e:#}");
        let c = Client::new(&one_answer("{\"message\": {\"content\": \"whole\"}, \"done\": false}\n{\"done\": true}\n"));
        assert_eq!(turn(&c, "tiny:test", &[], &o).unwrap(), "whole");
    }
}

#[cfg(test)]
mod ink_options_tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> llvq_runtime::inkling::Asked {
        let get = |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string());
        llvq_runtime::inkling::Asked {
            attn_window: get("attn-window"),
            speculative: get("speculative"),
            speculative_sampling: get("speculative-sampling"),
            attn_q8: get("attn-q8"),
            p1: get("p1"),
            spec_rows: get("spec-rows"),
            device_pick: get("device-pick"),
            spec_rule: get("spec-rule"),
            fused_commit: get("fused-commit"),
            fold_packs: get("fold-packs"),
            sampled_phases: get("sampled-phases"),
            sampled_head_q: get("sampled-head-q"),
            sampled_row_p: get("sampled-row-p"),
            sampled_draw: get("sampled-draw"),
            sampled_costs: get("sampled-costs"),
            rows_max: get("rows-max"),
            glue_sums: get("glue-sums"),
            attn_quad: get("attn-quad"),
            experts_lead: get("experts-lead"),
            spec_draft: get("spec-draft"),
        }
    }

    /// `llvq serve` given no option and the measurement door (`inkspec`, `inkverify`) resolve the defaults of
    /// `llvq_llm::inkling::options::defaults`, on every load; `inkrun` departs from them in the named options only
    /// (`options::BENCH_DEPARTS`, tested there with the bench's own call). A default given in clap here fails.
    #[test]
    fn the_three_doors_resolve_the_same_defaults() {
        use clap::Parser;
        use llvq_llm::inkling::options::{defaults, Door};
        let Some(Cmd::Serve {
            attn_window,
            speculative,
            speculative_sampling,
            attn_q8,
            p1,
            spec_rows,
            device_pick,
            spec_rule,
            fused_commit,
            fold_packs,
            rows_max,
            sampled_phases,
            sampled_head_q,
            sampled_row_p,
            sampled_draw,
            sampled_costs,
            glue_sums,
            attn_quad,
            experts_lead,
            spec_draft,
            ..
        }) = Cli::try_parse_from(["llvq", "serve"]).unwrap().cmd
        else {
            panic!("llvq serve parses as Serve")
        };
        let asked = llvq_runtime::inkling::Asked {
            attn_window,
            speculative,
            speculative_sampling,
            attn_q8,
            p1,
            spec_rows,
            device_pick,
            spec_rule,
            fused_commit,
            fold_packs,
            sampled_phases,
            sampled_head_q,
            sampled_row_p,
            sampled_draw,
            sampled_costs,
            rows_max,
            glue_sums,
            attn_quad,
            experts_lead,
            spec_draft,
        };
        for (b, fused) in [(Backend::Cuda, true), (Backend::Cuda, false), (Backend::Metal, true), (Backend::Metal, false), (Backend::Cpu, false)] {
            let serve = ink_settings(&asked, b).unwrap();
            assert_eq!(serve, llvq_runtime::inkling::InkOptions::default(), "clap gives no default of its own");
            let measured = llvq_runtime::inkling::measurement_options(b).unwrap();
            let (r, m) = (serve.resolve(Door::Serve, b.build(), fused).unwrap(), measured.resolve(Door::Serve, b.build(), fused).unwrap());
            assert_eq!(r, m, "{b:?} {fused}");
            let d = defaults(Door::Serve, b.build(), fused);
            assert_eq!((r.window, r.attn_q8, r.p1, r.speculative, r.sampling, r.spec), (d.window, d.attn_q8, d.p1, d.speculative, d.sampling, d.spec), "{b:?} {fused}");
            assert_eq!(r.glue_sums, d.glue_sums, "{b:?} {fused}");
            assert_eq!(
                (r.window, r.attn_q8, r.p1, r.speculative, r.sampling, r.spec, r.experts_lead),
                (d.window, d.attn_q8, d.p1, d.speculative, d.sampling, d.spec, d.experts_lead),
                "{b:?} {fused}"
            );
        }
    }

    /// `llvq serve --check-args`: the served line of a card job resolves on a Mac's build to the form it names, a
    /// refusal of the server is a refusal here, and an unknown build is refused. Its mutant: the resolution skipped.
    #[test]
    fn check_args_resolves_and_refuses_without_loading() {
        use clap::Parser;
        let run = |argv: &[&str]| -> anyhow::Result<String> {
            let Some(Cmd::Serve {
                local, prefix_cache, prefix_cache_max, attn_window, speculative, speculative_sampling, attn_q8, p1, spec_rows, device_pick,
                spec_rule, fused_commit, fold_packs, check_args, sampled_phases, sampled_head_q, sampled_row_p, sampled_draw,
                sampled_costs,
                rows_max,
                glue_sums,
                attn_quad,
                experts_lead,
                spec_draft,
            }) = Cli::try_parse_from(argv)?.cmd
            else {
                panic!("llvq serve parses as Serve")
            };
            let asked = llvq_runtime::inkling::Asked {
                attn_window, speculative, speculative_sampling, attn_q8, p1, spec_rows, device_pick, spec_rule, fused_commit, fold_packs,
                sampled_phases, sampled_head_q, sampled_row_p, sampled_draw, sampled_costs, rows_max, glue_sums,
                attn_quad, experts_lead, spec_draft,
            };
            check_serve_args(&local, prefix_cache.as_deref(), prefix_cache_max.as_deref(), &asked, &check_args.expect("given"))
        };
        let served = [
            "llvq", "serve", "--check-args", "cuda", "--local", "/nowhere/inkling.json", "--speculative", "on", "--speculative-sampling", "on",
            "--spec-rows", "wide", "--device-pick", "on", "--spec-rule", "tuned", "--attn-q8", "on", "--attn-window", "full",
        ];
        let line = run(&served).unwrap();
        assert!(line.contains("1 local file(s)") && line.contains("attention int8 g64") && line.contains("speculative on (sampled answers on)"), "{line}");
        assert!(line.contains("rows kernels wide, greedy picks on the card, auto rule tuned"), "{line}");
        let plain = run(&["llvq", "serve", "--check-args", "cuda", "--speculative", "off", "--speculative-sampling", "off", "--attn-q8", "on"]).unwrap();
        assert!(plain.contains("speculative off"), "{plain}");
        let e = run(&["llvq", "serve", "--check-args", "cuda", "--speculative", "off", "--spec-rows", "wide"]).unwrap_err().to_string();
        assert!(e.contains("--spec-rows") && e.contains("--speculative off"), "{e}");
        let e = run(&["llvq", "serve", "--check-args", "metal", "--speculative", "on"]).unwrap_err().to_string();
        assert!(e.contains("this build is metal"), "{e}");
        let e = run(&["llvq", "serve", "--check-args", "rocm"]).unwrap_err().to_string();
        assert!(e.contains("--check-args \"rocm\""), "{e}");
        assert!(run(&["llvq", "serve", "--check-args", "cuda", "--attn-q8", "int8"]).is_err());
    }

    fn refused(pairs: &[(&str, &str)], backend: Backend) -> String {
        ink_settings(&opts(pairs), backend).expect_err("refused").to_string()
    }

    /// Every refusal of the Inkling 2 options of `llvq serve`, by name, and what passes (audit 2026-12-13 B2): a bad
    /// value, an option of the CUDA loop on another build, an option of the speculative loop with `--speculative
    /// off`. Its mutants: the build check and the `--speculative off` check, each made to pass.
    #[test]
    fn the_serve_options_are_refused_by_name() {
        let none = ink_settings(&opts(&[]), Backend::Metal).unwrap();
        assert_eq!((none.speculative, none.sampling, none.attn_q8, none.p1), (None, None, None, 0));
        for (k, v) in [
            ("speculative", "yes"),
            ("speculative-sampling", "1"),
            ("attn-q8", "int8"),
            ("p1", "two"),
            ("spec-rows", "slot"),
            ("device-pick", "card"),
            ("spec-rule", "fast"),
            ("attn-window", "half"),
            ("fused-commit", "yes"),
            ("fold-packs", "yes"),
            ("rows-max", "12"),
            ("glue-sums", "wide"),
            ("attn-quad", "yes"),
            ("experts-lead", "yes"),
        ] {
            let e = refused(&[(k, v)], Backend::Cuda);
            assert!(e.contains(&format!("--{k}")) && e.contains(v), "{k} {v}: {e}");
        }
        for (k, v) in [
            ("speculative", "on"),
            ("speculative-sampling", "on"),
            ("attn-q8", "on"),
            ("p1", "five"),
            ("spec-rows", "wide"),
            ("device-pick", "on"),
            ("spec-rule", "tuned"),
            ("fused-commit", "on"),
            ("fold-packs", "on"),
            ("rows-max", "16"),
            ("attn-quad", "on"),
            ("experts-lead", "on"),
        ] {
            for b in [Backend::Metal, Backend::Cpu] {
                let e = refused(&[(k, v)], b);
                assert!(e.starts_with(&format!("--{k}")) && e.contains("this build is"), "{k} {v} on {}: {e}", b.label());
            }
            assert!(ink_settings(&opts(&[(k, v)]), Backend::Cuda).is_ok(), "{k} {v} on CUDA");
        }
        // The tree order of the glue is the bench's measurement mode, refused on every build.
        for b in [Backend::Cuda, Backend::Metal, Backend::Cpu] {
            assert_eq!(refused(&[("glue-sums", "tree")], b), llvq_llm::inkling::options::TREE_NOT_SERVED);
        }
        // Off is accepted on every build: it asks for what every build does.
        for (k, v) in [("speculative", "off"), ("speculative-sampling", "off"), ("attn-q8", "off"), ("p1", "none"), ("glue-sums", "chain")] {
            assert!(ink_settings(&opts(&[(k, v)]), Backend::Metal).is_ok(), "{k} {v}");
        }
        for (k, v) in [
            ("speculative-sampling", "on"),
            ("spec-rows", "wide"),
            ("device-pick", "off"),
            ("spec-rule", "tuned"),
            ("fused-commit", "off"),
            ("fold-packs", "off"),
            ("rows-max", "16"),
        ] {
            let e = refused(&[("speculative", "off"), (k, v)], Backend::Cuda);
            assert!(e.starts_with(&format!("--{k}")) && e.contains("--speculative off"), "{k} {v}: {e}");
        }
        let all = ink_settings(
            &opts(&[("speculative", "on"), ("spec-rows", "shared"), ("device-pick", "off"), ("spec-rule", "steady"), ("p1", "five")]),
            Backend::Cuda,
        )
        .unwrap();
        assert_eq!(all.spec_rows, Some(llvq_llm::inkling::SpecRows::Shared));
        assert_eq!((all.speculative, all.device_pick, all.p1), (Some(true), Some(false), llvq_llm::inkling::p1::FIVE));
    }
}
