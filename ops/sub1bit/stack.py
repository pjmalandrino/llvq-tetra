#!/usr/bin/env python3
"""One command for a whole recipe: block stage, global stage, optional float stage, evaluation. Runs the existing
scripts as subprocesses and reimplements none of them.

    stack.py recipes/<name>.json [--out DIR] [--final] [--dry-run | --check] [--from STAGE]

Stages, in order (`global2`, `float_train` and `float_recode` only if the recipe enables them):
    block            metric_ls.py     coding and block-wise training; block.script names another script with the same
                                      options, such as recode_dump.py, which also keeps the coded factors
    global           global_tune.py   scales under KL(original || student)
    float_train      argv given by the recipe, float.train
    float_recode     argv given by the recipe, float.recode; it must leave <stage>/recon/block_NN.safetensors
    global2          global_tune.py   again, on the last coded model
    eval_validation  sandbox.py --load-recon on the validation windows: the stored files, reloaded
    eval_test        sandbox.py --load-recon on the whole test split, ONLY with --final

The defaults of the scripts read the TEST split. Every command line but that of eval_test is refused unless it says
`--eval-split validation`, float stage included.

<out>/manifest.json is replaced atomically when a stage starts and when it ends. The same command run again keeps the
stages recorded as done, whose files are still there, and starts at the first other one; a stage is the unit, a killed
one starts over. Nothing is deleted: what a restart replaces is renamed <name>.old-<time>.
    a changed recipe      refused; --accept-recipe-change keeps the leading stages whose command line did not change
    --from STAGE          restart there, with a fresh copy of the scripts
    a live child          the lock on <out> is inherited by the running stage, so a stage that outlived a killed runner
                          blocks a second one until it ends

The scripts and matquant are copied to <out>/code at the first start and run from there, so that an edit in the
worktree cannot change a run between two stages.

--check runs the whole chain on 2 blocks with tiny budgets; its figures mean nothing. It wants an --out of its own.

In the argv of a float stage, {prev} is the reconstruction directory of the stage before, {block} and {float_train} the
directories of those stages, and {cache}, {seed}, {device}, {threads}, {eval_windows} are the run's. --out is appended.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNS = Path.home() / "llvq-sub1bit-runs"
NICE = ["nice", "-n", "15"]
CHECK = {"block": {"calib": 8, "holdout": 2, "steps0": 2, "steps": 2, "firsts": 128},
         "global": {"windows": 64, "steps": 8, "log_every": 4}, "eval_windows": 2, "blocks": 2,
         "float": ["--windows", "64", "--steps", "8", "--eval-windows", "2"]}
KEYS = {"": {"name", "note", "model", "seed", "device", "threads", "spec", "spec_blocks", "eval_windows", "block",
             "global", "float", "global2"},
        "block": {"script", "switches", "calib", "holdout", "steps0", "steps", "firsts", "firsts_batch", "firsts_weight",
                  "loss_windows"},
        "global": {"switches", "windows", "holdout", "steps", "log_every"},
        "global2": {"enabled", "switches", "windows", "holdout", "steps", "log_every"},
        "float": {"enabled", "train", "recode", "check_train", "check_recode"}}
OPTIONAL = {"script", "switches", "check_train", "check_recode"}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, text):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------- recipe and command lines

def read_recipe(arg):
    found = [p for p in (Path(arg), HERE / arg, HERE / "recipes" / f"{arg}.json") if p.is_file()]
    if not found:
        raise SystemExit(f"no recipe {arg}")
    r = json.loads(found[0].read_text())
    for part, want in KEYS.items():
        have = set(r[part] if part else r)
        if have - want or want - have - OPTIONAL:
            raise SystemExit(f"{found[0]}: {part or 'top level'}: unknown {sorted(have - want)}, "
                             f"missing {sorted(want - have - OPTIONAL)}")
    if r["device"] not in ("cpu", "mps"):
        raise SystemExit(f"{found[0]}: device {r['device']!r}")
    return r


def flags(d, keys):
    return [x for k in keys for x in (f"--{k.replace('_', '-')}", str(d[k]))]


def plan(r, out, cache, check, final):
    """[(stage, script, argv)]. No path of the worktree in it: main prefixes the scripts' copy."""
    windows = CHECK["eval_windows"] if check else r["eval_windows"]
    base = lambda name: ["--device", r["device"], "--cache", str(cache), "--threads", str(r["threads"]),
                         "--out", str(out / name), "--model", r["model"], "--seed", str(r["seed"])]
    val = ["--eval-windows", str(windows), "--eval-split", "validation"]
    b = {**r["block"], **(CHECK["block"] if check else {})}
    argv = [*b.get("switches", []), "--fp-ppl", *val, "--train", "comp", "--save-recon",
            *flags(b, ("loss_windows", "firsts", "firsts_batch", "firsts_weight", "calib", "holdout", "steps0", "steps")),
            "--spec", r["spec"]]
    if r["spec_blocks"]:
        argv += ["--spec-blocks", r["spec_blocks"]]
    if check:
        argv += ["--blocks", str(CHECK["blocks"])]
    stages, prev = [("block", b.get("script", "metric_ls.py"), base("block") + argv)], out / "block" / "recon"

    def tune(name):
        g = {**r[name], **(CHECK["global"] if check else {})}
        return (name, "global_tune.py", base(name) + [*g.get("switches", []), *val, "--save-recon", "--recon", str(prev),
                                                      *flags(g, ("windows", "holdout", "steps", "log_every"))])

    stages.append(tune("global"))
    prev = out / "global" / "recon"
    if r["float"]["enabled"]:
        for mode in ("train", "recode"):
            f, name = r["float"], f"float_{mode}"
            fill = {"prev": prev, "block": out / "block", "float_train": out / "float_train", "cache": cache,
                    "seed": r["seed"], "device": r["device"],
                    "threads": r["threads"], "eval_windows": windows}
            script, *args = [x.format(**fill) for x in f[mode]]
            args += (CHECK["float"] + f.get(f"check_{mode}", [])) if check else []
            stages.append((name, script, args + ["--out", str(out / name)]))
            prev = out / name / "recon"
        dumped = any("{block}/factors" in x for x in r["float"]["train"] + r["float"]["recode"])
        if dumped and stages[0][1] == "metric_ls.py":
            raise SystemExit("the float stage reads {block}/factors, which metric_ls.py does not write: "
                             "set block.script to recode_dump.py")
    if r["global2"]["enabled"]:
        stages.append(tune("global2"))
        prev = out / "global2" / "recon"
    load = ["--fp-ppl", "--load-recon", str(prev)]
    stages.append(("eval_validation", "sandbox.py", base("eval_validation") + load + val))
    if final:
        stages.append(("eval_test", "sandbox.py", base("eval_test") + load + ["--eval-split", "test", "--eval-windows", "all"]))
    for name, _, argv in stages:
        splits = [(x, *argv[i + 1:i + 2]) for i, x in enumerate(argv) if x.startswith("--eval-s")]
        if name != "eval_test" and (not splits or set(splits) != {("--eval-split", "validation")}):
            raise SystemExit(f"stage {name} would not read the validation split: say --eval-split validation, once")
    return stages


# ---------------------------------------------------------------- bits

def predict(r, blocks=None):
    """Bits a weight over the coded blocks by the scripts' own rank and billing rules; None if a compressor is not
    one whose size is known in advance."""
    import product2
    import sandbox as sb
    from huggingface_hub import hf_hub_download
    c = json.loads(Path(hf_hub_download(r["model"], "config.json")).read_text())
    d, f, q, kv = (c["hidden_size"], c["intermediate_size"], c["num_attention_heads"] * c["head_dim"],
                   c["num_key_value_heads"] * c["head_dim"])
    shapes = {"q": (q, d), "k": (kv, d), "v": (kv, d), "o": (d, q), "gate": (f, d), "up": (f, d), "down": (d, f)}
    word = lambda arm: 48 if arm == "tetra" else 14 + 3 * int(arm.removeprefix("tetrak"))
    const = lambda arm: 32 if arm == "tetra" else 16
    n_blocks, base = c["num_hidden_layers"], sb.parse_spec(r["spec"])
    over, total, size = sb.parse_spec_blocks(r["spec_blocks"], r["spec"], n_blocks), 0, 0
    for L in range(min(blocks or n_blocks, n_blocks)):
        for t, comp in over.get(L, base).items():
            (n, m), p = shapes[t], comp.split(":")
            mp = m + -m % 24
            if p[0] == "lr2":
                rf = p[-1] == "rf"
                fmt = (p[3], int(p[4]), p[5], int(p[6]), rf)
                bits = product2.total_bits(n, m, product2.rank_for(float(p[1]), n, m, *fmt), *fmt)
            elif p[0] == "lr" and p[2] == "mq" and p[3].startswith("tetra"):
                w = float(p[4]) if len(p) == 5 else 48
                k = sb.budget_rank(float(p[1]), w / 24, n, m, 24)
                bits = k * (mp + n) * w / 24 + 16 * (k + n) + 2 * const(p[3])
            elif p[0] == "mq" and p[1].startswith("tetra") and p[2:] == ["pad"]:
                bits = n * mp * word(p[1]) / 24 + 16 * n + const(p[1])
            else:
                return None
            row = {"n": n, "m": m, "type": t, "compressor": comp, "bits": {"total": bits, "scales": 0, "row_scales": 1}}
            sb.charge_scales(row)
            total, size = total + row["bits"]["total"], size + n * m
    return total / size


def bits_of(name, res, before, block):
    """(bits a weight over the coded blocks, where the figure comes from)."""
    for src in (res.get("rates") or {}, res):
        if src.get("bpw_compressed"):
            return src["bpw_compressed"], "sandbox accounting"
    if name == "float_train":
        return None, "one factor in floats, not a coded model"
    if name == "float_recode":
        ranks = lambda rows: {(x["block"], x["type"]): x.get("rank") for x in rows}
        if ranks(res.get("recode", [])) != ranks(block["matrices_detail"]):
            return None, "recoded at other ranks than the block stage: the script reports no rate"
        return block["bpw_compressed"], "block stage, same ranks"
    return before, "stage before, no code changed"


# ---------------------------------------------------------------- running

def digest(name, stage_dir, before, block, has_recon):
    """The figures of a finished stage, read in its result.json; raises SystemExit if its files are not whole."""
    path = stage_dir / "result.json"
    if not path.exists():
        raise SystemExit(f"stage {name} ended without {path}")
    res = json.loads(path.read_text())
    n = len(list((stage_dir / "recon").glob("block_*.safetensors")))
    if has_recon and n != block_count(res, block):
        raise SystemExit(f"stage {name}: {n} files in {stage_dir / 'recon'}, {block_count(res, block)} wanted; the "
                         f"stages after it read them")
    ppl = lambda k: (res.get(k) or {}).get("ppl")
    bpw, source = bits_of(name, res, before, block or res)
    windows, fp = (res.get("after") or res.get("compressed"))["windows"], (block or res).get("fp") or {}
    original = ppl("fp") or (fp.get("ppl") if fp.get("windows") == windows else None)     # both read validation
    return {"ppl_before": ppl("before"), "ppl_after": ppl("after") or ppl("compressed"), "ppl_original": original,
            "eval_windows": windows,
            "held_kl_before": res.get("held_kl_before"), "held_kl_after": res.get("held_kl_after"),
            "bpw": bpw, "bpw_source": source, "recon_files": n, "result_sha256": sha(path)}


def block_count(res, block):
    return (block or res)["compressed_blocks"]


def versions():
    v = {"python": platform.python_version(), "macos": platform.mac_ver()[0]}
    for p in ("torch", "numpy", "scipy", "transformers", "safetensors", "huggingface_hub", "tokenizers"):
        try:
            v[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            v[p] = None
    return v


def snapshot(code):
    """The scripts and matquant, laid out as sandbox.py looks for them. Built aside, then renamed: never half a copy."""
    if not code.exists():
        tmp = code.with_name(f"code.{os.getpid()}.tmp")
        for src in [*sorted(HERE.glob("*.py")), *sorted(HERE.glob("*.c")), REPO / "target" / "release" / "matquant"]:
            dst = tmp / src.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        os.replace(tmp, code)
    return {str(p.relative_to(code)): sha(p) for p in sorted(code.rglob("*"))
            if p.suffix in (".py", ".c") or p.name == "matquant"}


def aside(path):
    if path.exists():
        os.replace(path, path.with_name(f"{path.name}.old-{time.strftime('%Y%m%d-%H%M%S')}"))


def run_stage(cmd, stage_dir, env, lock, started):
    """Return code of the stage. SIGTERM, SIGINT and SIGHUP stop the stage before the runner."""
    stage_dir.mkdir(parents=True)
    with open(stage_dir / "stdout.log", "w") as f:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env,
                             cwd=stage_dir, start_new_session=True, pass_fds=(lock,))

    def stop(sig, _):      # only raises: waiting here would deadlock on the lock that p.wait() below already holds
        raise SystemExit(f"signal {sig}: stage {stage_dir.name} stopped; the same command resumes at it")

    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        for s, h in before.items():
            if h != signal.SIG_IGN:      # nohup
                signal.signal(s, stop)
        started(p.pid)
        return p.wait()
    except BaseException:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
        raise
    finally:
        for s, h in before.items():
            signal.signal(s, h)


# ---------------------------------------------------------------- report

def summary(man):
    r, num = man["recipe"], lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    lines = [f"# {r['name']}{' (--check: 2 blocks, tiny budgets, figures mean nothing)' if man['check'] else ''}", "",
             f"spec `{r['spec']}`" + (f", blocks `{r['spec_blocks']}`" if r["spec_blocks"] else "") +
             f", seed {r['seed']}, {r['device']}; predicted {num(man['predicted_bpw'], 4)} b/w", "",
             "| stage | ppl before | ppl after | windows | original | ratio | held-out KL | b/w | wall |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, e in man["stages"].items():
        if e["returncode"] != 0:
            lines.append(f"| {name} | failed, code {e['returncode']} | | | | | | | {e['seconds'] / 60:.1f} min |")
            continue
        o = e["ppl_original"]
        kl = " -> ".join(num(e[k], 4) for k in ("held_kl_before", "held_kl_after") if e[k] is not None) or "-"
        split = " test" if name == "eval_test" else ""
        lines.append(f"| {name} | {num(e['ppl_before'])} | {num(e['ppl_after'])} | {e['eval_windows']}{split} | {num(o)} | "
                     f"{num(e['ppl_after'] / o if o else None, 3)} | {kl} | {num(e['bpw'], 4)} | {e['seconds'] / 60:.1f} min |")
    lines += ["", f"b/w: the coded blocks' projections, scales billed. Total {sum(e['seconds'] for e in man['stages'].values()) / 60:.1f} min."]
    lines += [f"WARNING: {w}" for w in warnings(man)]
    return "\n".join(lines) + "\n"


def warnings(man):
    s, out = {k: e for k, e in man["stages"].items() if e["returncode"] == 0}, []
    if "block" in s and man["predicted_bpw"] and abs(s["block"]["bpw"] - man["predicted_bpw"]) > 1e-9:
        out.append(f"the block stage bills {s['block']['bpw']:.6f} b/w where {man['predicted_bpw']:.6f} was predicted")
    names = list(s)
    if "eval_validation" in s:
        last, ev = s[names[names.index("eval_validation") - 1]], s["eval_validation"]
        if abs(ev["ppl_after"] / last["ppl_after"] - 1) > 1e-3:
            out.append(f"the stored files read {ev['ppl_after']:.4f} once reloaded, the stage that wrote them {last['ppl_after']:.4f}")
    if len({json.dumps(e["sha256"], sort_keys=True) for e in s.values()}) > 1:
        out.append("the stages did not all run the same scripts: compare the sha256 of the manifest")
    return out


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("recipe", help="a path, or the name of a file of recipes/")
    p.add_argument("--out", help="default ~/llvq-sub1bit-runs/stack/<recipe name>, _check added under --check")
    p.add_argument("--cache", default=str(RUNS / "cache"))
    p.add_argument("--final", action="store_true", help="also read the whole test split, once everything is chosen")
    p.add_argument("--dry-run", action="store_true", help="print the command lines and the predicted bits")
    p.add_argument("--check", action="store_true", help="the whole chain on 2 blocks with tiny budgets")
    p.add_argument("--from", dest="start", metavar="STAGE", help="restart from this stage")
    p.add_argument("--accept-recipe-change", action="store_true")
    p.add_argument("--device", help="added by the runner itself; must be the recipe's")
    a = p.parse_args(argv)
    if a.check and a.final:
        p.error("--check never reads the test split")
    return a


def main(a):
    r = read_recipe(a.recipe)
    if a.device not in (None, r["device"]):
        raise SystemExit(f"--device {a.device}: the recipe says {r['device']}")
    if a.device is None and not a.dry_run:
        # governor.sh pauses any python of this venv whose command line lacks "--device mps", and may never resume it.
        os.execv(sys.executable, [sys.executable, *sys.argv, "--device", r["device"]])
    env = dict(os.environ)
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(HERE))
    out = Path(a.out or RUNS / "stack" / (r["name"] + ("_check" if a.check else ""))).expanduser().resolve()
    code, man_path = out / "code", out / "manifest.json"
    stages = plan(r, out, Path(a.cache).expanduser().resolve(), a.check, a.final)
    names = [s[0] for s in stages]
    command = lambda script, argv: [*NICE, sys.executable, str(code / "ops" / "sub1bit" / script), *argv]
    if a.start and a.start not in names:
        raise SystemExit(f"--from {a.start}: the stages are {', '.join(names)}")
    for _, script, _ in stages:
        if not (HERE / script).is_file():
            raise SystemExit(f"no script {script}")
    predicted = predict(r, CHECK["blocks"] if a.check else None)
    if a.dry_run:
        print(f"{r['name']}: {r['note']}\npredicted " + ("bits unknown for this spec" if predicted is None else
              f"{predicted:.6f} b/w over the coded blocks, scales billed"))
        for name, script, argv in stages:
            print(f"\n[{name}]\n{shlex.join(command(script, argv))}")
        return

    out.mkdir(parents=True, exist_ok=True)
    lock = os.open(out / ".lock", os.O_RDWR | os.O_CREAT)
    man = json.loads(man_path.read_text()) if man_path.exists() else None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out} is in use by a runner or by a stage that outlived one: {(man or {}).get('running')}")
    fresh = {"recipe": r, "check": a.check, "predicted_bpw": predicted, "created": now(), "versions": versions(),
             "stages": {}, "running": None}
    if man is None:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise SystemExit(f"{out} holds files and no manifest.json: give an --out of its own")
        man = fresh
    if man["check"] != a.check:
        raise SystemExit(f"{out} is {'' if man['check'] else 'not '}a --check run: give another --out")
    if man["recipe"] != r:
        diff = sorted(k for k in {*r, *man["recipe"]} if r.get(k) != man["recipe"].get(k))
        if not a.accept_recipe_change:
            raise SystemExit(f"the recipe has changed since {man_path} was started (fields: {', '.join(diff)}). Give another "
                             f"--out, restore the recipe, or say --accept-recipe-change to keep the leading stages whose "
                             f"command line is the same")
        print(f"recipe change accepted: {', '.join(diff)}")
        man.update(recipe=r, predicted_bpw=predicted)

    # The leading stages that stay: recorded as done, same command line, files as they were left.
    keep = 0
    for name, script, argv in stages[: names.index(a.start) if a.start else None]:
        e = man["stages"].get(name)
        if not e or e["returncode"] != 0:
            break
        if [e["script"], e["argv"]] != [script, argv]:
            if not a.accept_recipe_change:
                raise SystemExit(f"stage {name} was run with another command line (runner or --cache changed): say --from {name}")
            break
        path = out / name
        if not (path / "result.json").exists() or sha(path / "result.json") != e["result_sha256"] or \
                len(list((path / "recon").glob("block_*.safetensors"))) != e["recon_files"]:
            print(f"stage {name}: files missing or changed since it ended")
            break
        print(f"[{name}] already done at {e['end']}, kept")
        keep += 1
    if a.start and keep < names.index(a.start):
        raise SystemExit(f"--from {a.start}: stage {names[keep]} is not done")
    if keep < len(stages):
        kept = set(names[:keep])
        man["stages"] = {k: e for k, e in man["stages"].items() if k in kept}
        for name in {"block", "global", "float_train", "float_recode", "global2", "eval_validation", "eval_test"} - kept:
            aside(out / name)
        if a.start:
            aside(code)
    man["running"] = None
    save = lambda: write(man_path, json.dumps(man, indent=1) + "\n")
    hashes = snapshot(code)
    save()

    for i, (name, script, argv) in enumerate(stages[keep:], keep):
        cmd, t0 = command(script, argv), time.time()
        entry = {"script": script, "argv": argv, "command": shlex.join(cmd), "start": now(), "device": r["device"],
                 "seed": r["seed"], "sha256": hashes, "versions": versions()}

        def started(pid):
            man["running"] = {"stage": name, "pid": pid, "start": entry["start"]}
            save()

        print(f"[{name}] started {entry['start']}, log {out / name / 'stdout.log'}", flush=True)
        rc = run_stage(cmd, out / name, env, lock, started)
        entry.update(end=now(), seconds=round(time.time() - t0, 1), returncode=rc)
        failure = f"exit code {rc}" if rc else None
        if not rc:
            before = man["stages"][names[i - 1]]["bpw"] if i else None
            if names[i - 1] == "float_train":
                before = None
            block = json.loads((out / "block" / "result.json").read_text()) if i else None
            try:
                entry.update(digest(name, out / name, before, block, not name.startswith("eval_")))
            except SystemExit as e:
                failure = entry["failure"] = str(e)
                entry["returncode"] = -1
        man["stages"][name], man["running"] = entry, None
        save()
        write(out / "SUMMARY.md", summary(man))
        if failure:
            tail = (out / name / "stdout.log").read_text().splitlines()[-15:]
            raise SystemExit("\n".join([f"[{name}] FAILED: {failure}", *tail]))
        print(f"[{name}] done in {entry['seconds'] / 60:.1f} min, perplexity {entry['ppl_after']:.4f}", flush=True)
    text = summary(man)
    write(out / "SUMMARY.md", text)
    print("\n" + text)


if __name__ == "__main__":
    main(parse_args())
