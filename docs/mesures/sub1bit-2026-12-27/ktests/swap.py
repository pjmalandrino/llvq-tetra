"""LINES-CONTEXT (a): U's block-stage state (GEO2ID_Q06_b1.0); gate and up coding errors replaced by their ROT form, in place. CPU, evaluation only.
swap.py gate   -> reproduces the held-out KL only.   swap.py run -> gate, then D_k for 28 blocks, then D_all."""
import json,os,sys,time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[v]="4"
sys.path.insert(0,str(Path(__file__).resolve().parent))
import b5, g4, recipe_geom2 as g2, numpy as np, torch
gt=g2.recipe.ml.gt; sb=g2.sb; torch.set_num_threads(4)
R=Path.home()/"llvq-sub1bit-runs"; U=R/"GEO2ID_Q06_b1.0"; WANT=1.25807
a=gt.parse_args(["--recon",str(U/"recon"),"--out","unused","--windows","512","--holdout","16","--eval-split","validation"])
ids=sb.split_ids(g4.MODEL,g4.REV,"train",R/"cache"); win=gt.training_windows(ids,a)
teacher=torch.load(next((R/"cache").glob(f"teacher_{g4.REV[:12]}_wt2train_c2048_s512_n512_seed0_mps.pt")))
m=g4.load(U); head=m.embed_tokens.weight.detach()
@torch.no_grad()
def held(): return [gt.kl_grad(gt.hidden(m,win[i]),teacher[i].float(),head,False)[0] for i in range(496,512)]
t0=time.time(); base=np.array(held()); print(f"gate: held-out KL {base.mean():.5f}, recipe {WANT}, {time.time()-t0:.0f} s",flush=True)
assert abs(base.mean()-WANT)<1e-4
if sys.argv[1]!="run": raise SystemExit
o=g4.load(); mats=lambda x,L:{t:getattr(x.layers[L].mlp,f"{t}_proj").weight for t in ("gate","up")}
W0=[{t:w.detach().double().numpy().copy() for t,w in mats(o,L).items()} for L in range(28)]; del o
grid=sb.grid(ids,2048); idx=json.loads((U/"result.json").read_text())["calib_window_indices"]
H=[h.numpy() for h in b5.pass_(m,grid[idx],False)[0]]
rot={j["name"]:j["s"] for j in map(json.loads,open(R/"GEO2ROT_Q06_b1.0/geom.jsonl"))}
old=[{t:w.detach().clone() for t,w in mats(m,L).items()} for L in range(28)]; new=[]; info=[]
for L in range(28):
    n={}
    for t in ("gate","up"):
        W=old[L][t].double().numpy(); k=np.abs(W).sum(1)>0; e2,i=g2.transform("ROT",f"L{L}.{t}.K",W[k]-W0[L][t][k],H[L]); x=W.copy(); x[k]=W0[L][t][k]+e2
        n[t]=torch.from_numpy(x).float(); info.append(dict(L=L,t=t,s=i["s"],fro2=i["fro2_ratio"],match=i["dist_new"]/i["dist"]-1))
    new.append(n)
for t in ("gate","up"): print("block 0",t,"scale here",[i["s"] for i in info if i["L"]==0 and i["t"]==t][0],"in the ROT arm",rot[f"L0.{t}.K"],flush=True)
assert all(abs(i["s"]/rot[f"L0.{i['t']}.K"]-1)<1e-4 for i in info if i["L"]==0) and max(abs(i["match"]) for i in info)<1e-9
@torch.no_grad()
def put(L,w):
    for t,p in mats(m,L).items(): p.copy_(w[t])
D=[]
for L in range(28):
    put(L,new[L]); x=np.array(held())-base; put(L,old[L]); D.append(x); print(f"D_{L} {x.mean():+.5f} se {x.std(ddof=1)/4:.5f}",flush=True)
assert abs(np.mean(held())-base.mean())<1e-9
for L in range(28): put(L,new[L])
al=np.array(held())-base; print(f"D_all {al.mean():+.5f} se {al.std(ddof=1)/4:.5f} | sum D_k {np.mean(D,1).sum():+.5f} | sum/D_all {np.mean(D,1).sum()/al.mean():.3f} | negative {(np.mean(D,1)<0).sum()} of 28",flush=True)
json.dump(dict(base=base.tolist(),D=np.array(D).tolist(),all=al.tolist(),info=info),open(Path(__file__).with_name("swap.json"),"w"))
