"""Readings on the saved block-stage states of ID, ROT, SIGc (coordinator's list, after the runs). CPU, 4 validation windows, no training.
gate, up: e' = (coded - original) on kept rows, from the recon. down: its target (refit, dose) is not saved, so only geom.jsonl."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import g4, numpy as np, torch, torch.nn.functional as F
from safetensors.torch import load_file
torch.set_num_threads(6)
R=Path.home()/"llvq-sub1bit-runs"; ARMS=("ID","ROT","SIGc"); run={a:R/f"GEO2{a}_Q06_b1.0" for a in ARMS}
win=g4.sb.grid(g4.sb.split_ids(g4.MODEL,g4.REV,"validation",R/"cache"),2048)[:4]
med=lambda x:float(np.median(x)); out={}
# --- geom.jsonl and logs
dose,kept,solve={},{},{}
for a in ARMS:
    t=(R/f"GEO2{a}_Q06_b1.0.log").read_text()
    dose[a]=[float(x) for x in re.findall(r"block \d+ dose ([\d.]+):",t)]
    solve[a]=[(float(x),float(y),r) for x,y,r in re.findall(r"solve down: held-out loss ([\d.]+) -> ([\d.]+), ridge (\S+)",t)]
    out[a]={"dose_kl":[[float(v) for v in x] for x in re.findall(r"beta 0.0 ([\d.]+), beta 0.5 ([\d.]+), beta 1.0 ([\d.]+)",t)],"drift":[float(x) for x in re.findall(r"\|teacher\|\^2 ([\d.]+)",t)],"dose":dose[a],"solve":solve[a]}
    J=[json.loads(l) for l in open(run[a]/"geom.jsonl")]; assert len(J)==140
    for t in ("gate","up","down"):
        v=[j for j in J if j["name"].split(".")[1]==t]
        if t=="down": v=[v[3*L+{0.:0,.5:1,1.:2}[dose[a][L]]] for L in range(28)]
        out[a][t]={"fro2":[j["fro2_ratio"] for j in v],"match":max(abs(j["dist_new"]/j["dist"]-1) for j in v),"dist":[j["dist"] for j in v],"k":[j.get("k") for j in v]}
        f=np.array(out[a][t]["fro2"]); print(f"(1) {a:4s} {t:4s} Fro norm e'/e median {med(np.sqrt(f)):.3f} range {np.sqrt(f).min():.3f}-{np.sqrt(f).max():.3f} | (2a) coder H match, worst {out[a][t]['match']:.1e} | k {out[a][t]['k'] if a=='SIGc' else ''}")
for a in ARMS:
    n=sum(x!=y for x,y in zip(dose[a],dose["ID"])); c={b:dose[a].count(b) for b in (0.,.5,1.)}
    s=np.array([x[:2] for x in solve[a]]); k=np.array(out[a]["dose_kl"])
    print(f"(5) {a:4s} doses {c}, differs from ID on {n} blocks; solve down, held loss before {med(s[:,0]):.4f} after {med(s[:,1]):.4f}, median share removed {med(1-s[:,1]/s[:,0]):.3f}; refit gain on held-out KL (beta 0 minus chosen): sum {float((k[:,0]-k.min(1)).sum()):.4f} median {med(k[:,0]-k.min(1)):.5f}")
# --- streams
orig=g4.load(); W0={(L,t):getattr(b.mlp,f"{t}_proj").weight.detach().clone() for L,b in enumerate(orig.layers) for t in ("gate","up")}
h=g4.mids(orig,win); s={a:g4.mids(g4.load(run[a]),win) for a in ARMS}
g0=[b.post_attention_layernorm.weight.detach().double() for b in orig.layers]
nz=lambda x,g:(x.double()*torch.rsqrt(x.double().square().mean(-1,keepdim=True)+1e-6)*g)
P={(a,L):load_file(str(run[a]/"recon"/f"block_{L:02d}.safetensors")) for a in ARMS for L in range(28)}
I={}
cell={a:[] for a in ARMS}
for L in range(28):
    zc=nz(h[L],g0[L]); Mc=zc.T@zc/len(zc); zo={a:nz(s[a][L],g0[L]) for a in ARMS}
    for a in ARMS:
        p=P[a,L]; assert torch.equal(p[f"layers.{L}.post_attention_layernorm.weight"].double(),g0[L])
        for t in ("gate","up"):
            W=p[f"layers.{L}.mlp.{t}_proj.weight"].double(); I[a,L]=k=W.abs().sum(1)>0; w0=W0[L,t].double()[k]; E=W[k]-w0
            en=lambda z:float((z@E.T).square().sum(1).mean()); c,own,com=en(zc),en(zo[a]),en(zo["ID"])
            cell[a].append(dict(L=L,t=t,fro2=float(E.square().sum()),clean=c,clean_rel=c/float((zc@w0.T).square().sum(1).mean()),own=own,common=com,r2_own=own/c,r2_common=com/c))
for a in ARMS:
    out[a]["cells"]=cell[a]; out[a]["same_neurons_as_ID"]=[int((I[a,L]&I["ID",L]).sum()) for L in range(28)]
    d=[float(((s[a][L]-h[L]).square().sum(-1)/h[L].square().sum(-1)).median()) for L in range(28)]; out[a]["t"]=d
    for t in ("gate","up"):
        x=[c for c in cell[a] if c["t"]==t]; y=[c for c in cell["ID"] if c["t"]==t]; q=lambda k:med([u[k]/v[k] for u,v in zip(x,y)])
        print(f"{a:4s} {t:4s} against ID, median of 28: Fro2 {q('fro2'):.3f} | (2b) clean stream {q('clean'):.3f} | (3) perturbed own {q('own'):.3f} common {q('common'):.3f} | r2 own {med([c['r2_own'] for c in x]):.3f} r2 common {med([c['r2_common'] for c in x]):.3f}")
    print(f"(5) {a:4s} neurons shared with ID, of 1482: median {med(out[a]['same_neurons_as_ID'])}, min {min(out[a]['same_neurons_as_ID'])}; |d|2/|h|2 median over blocks {med(d):.4f}, last block {d[-1]:.4f}",flush=True)
json.dump(out,open(sys.argv[1],"w"))
# --- (4) coding error of gate+up alone: kept rows coded, every other weight original. Singles, their sum, all blocks together. KL(orig||.)
E4=orig.embed_tokens.weight; X=torch.stack([torch.from_numpy(np.asarray(w[:1024])).long() for w in win]); 
@torch.no_grad()
def head(m): return m(input_ids=X,use_cache=False).last_hidden_state[:,1:].reshape(-1,1024)[::4]
with torch.no_grad(): base=F.log_softmax(head(orig)@E4.T,-1)
def kl(m):
    with torch.no_grad(): q=F.log_softmax(head(m)@E4.T,-1); return float((base.exp()*(base-q)).sum(-1).mean())
def put(L,a):
    for t in ("gate","up"):
        w=W0[L,t].clone()
        if a: k=I[a,L]; w[k]=P[a,L][f"layers.{L}.mlp.{t}_proj.weight"][k]
        getattr(orig.layers[L].mlp,f"{t}_proj").weight.data.copy_(w)
for a in ARMS:
    v=[]
    for L in range(28): put(L,a); v.append(kl(orig)); put(L,None)
    for L in range(28): put(L,a)
    j=kl(orig)
    for L in range(28): put(L,None)
    out[a]["single_gateup"],out[a]["joint_gateup"]=v,j
    print(f"(4) {a:4s} gate+up coding error only: sum of 28 single KL {sum(v):.4f}, all together {j:.4f}, joint/sum {j/sum(v):.3f}",flush=True)
assert abs(kl(orig))<1e-6
json.dump(out,open(sys.argv[1],"w"))
