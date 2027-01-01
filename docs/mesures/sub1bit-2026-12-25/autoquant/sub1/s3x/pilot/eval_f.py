"""build/eval_lots.py's own reading, on lots V20 (the gate against the build's log) and F only. C4 and ARC are not read. Same functions, same positions, same keys.
usage: eval_f.py NAME=RUN_DIR   (GPU lock held by the caller)   -> pilot/eval/NAME.npz, NAME.json"""
import sys; from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "build"))
import eval_lots as E, json, re, numpy as np
name, d = sys.argv[1].split("=", 1); d = Path(d); E.DEV, E.OUT, E.GATES, E.H0 = "mps", HERE / "eval", {}, {}; E.OUT.mkdir(exist_ok=True); assert not (E.OUT / f"{name}.npz").exists(), "already read"
E.LOT = {k: v for k, v in E.lots().items() if k != "C4"}; E.REF = E.base(); E.gate("original, V20 perplexity", E.summary(E.text(E.REF, "V20"))["ppl"], 11.8176, 1e-3)
w = float(re.findall(r"\] perplexity ([\d.]+) on 20 windows", Path(f"{d}.log").read_text(errors="replace"))[-1]); m = E.coded(d); D, J = {}, dict(name=name, run=str(d), label="measured", dtype="float32")
for lot in ("V20", "F"):
    R = E.text(m, lot); D |= {f"{lot}_{k}": R[:, i] for i, k in enumerate(("kl", "top1", "ce", "ce0"))}; J[lot] = dict(E.summary(R), sha256=E.sha(E.LOT[lot]))
    if lot == "V20": E.gate(f"{name}, V20 perplexity against {d.name}.log", J[lot]["ppl"], w, 1e-3 * w)
np.savez(E.OUT / f"{name}.npz", **D); (E.OUT / f"{name}.json").write_text(json.dumps(J, indent=1)); E.say(name, json.dumps(J["F"]))
