import json,re,sys,statistics as S
from pathlib import Path
from safetensors.torch import load_file
import torch,glob
R=Path.home()/"llvq-sub1bit-runs"; o=json.load(open("b5_damp.json")); u=json.load(open("b5.json"))["ID"]["cells"]
P={}
for f in glob.glob(str(Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87*/model*.safetensors")): P|=load_file(f)
P={k.removeprefix("model."):v.double() for k,v in P.items()}
def fro(run,L,t):
    k=f"layers.{L}.mlp.{t}_proj.weight"; W=load_file(str(R/run/"recon"/f"block_{L:02d}.safetensors"))[k].double(); i=W.abs().sum(1)>0
    return float((W[i]-P[k][i]).norm())
def E(run): return {(int(a),t):float(e) for a,t,e in re.findall(r"block (\d+) ([qkvo]): \w products E ([\d.]+)",(R/f"{run}.log").read_text())}
eu=E("GEO2ID_Q06_b1.0")
for n,x in o.items():
    c=x["cells"]; run=Path(x["run"]).name; m=lambda k,t:S.median(c[f"{L}.{t}"][k]/u[f"{L}.{t}"][k] for L in range(28)); e=E(run)
    print(n,"held/calib",round(x["median_ratio"],4),{t:dict(calib=round(m("dist_calib",t),3),held=round(m("dist_held",t),3),calib_rel=round(m("rel_calib",t),3),fro=round(S.median(fro(run,L,t)/fro("GEO2ID_Q06_b1.0",L,t) for L in range(28)),3)) for t in("gate","up")})
    print("  whole-product error E over U, median",{t:round(S.median(e[L,t]/eu[L,t] for L in range(28)),3) for t in "qkvo"},"t median",{g:round(S.median(v for k,v in x["t"].items() if k.endswith(g)),4) for g in("att","mlp")})
