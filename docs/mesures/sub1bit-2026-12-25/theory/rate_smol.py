"""SmolLM2's map at 0.5, 0.75, 1.5 b/w predicted from its map at 1.0 and its spectra. Written before those maps are read."""
from common import *
import carto as ca, csv
from types import SimpleNamespace as NS
z=np.load("spec_smol.npz"); ks=z["ks"]; n=32; hid,wid=960,2560
rd=lambda p:{(int(r["block"]),r["group"],r["candidate"],r["kind"]):r for r in csv.DictReader(open(p))}
F=rd(R/"cuda_port/maps/smol/full/map.csv"); f1=rd(R/"cuda_port/maps/smol/first/map.csv")
def plan(b): return next(k for n_,r,k in ca.mlp_plan(NS(bpw=b,mlp_rank=None,keep=None),hid,wid)[0] if n_=="neurons")
rank=lambda b,t:ca.product_bits(b,*{"q":(960,960),"k":(320,960),"v":(320,960),"o":(960,960)}[t])[0]
E=lambda L,k:0. if k>=wid else float(np.exp(np.interp(np.log(k),np.log(ks),np.log(z[f"E{L}"]))))
tail=lambda t,L,r:(lambda e:e[r:].sum()/e.sum())(z[f"sv_{t}{L}"])
tot={}
for b in (0.5,0.75,1.0,1.5):
    m=a=0
    for L in range(n):
        c=float(F[L,"mlp","neurons","coded"]["kl"]); f=float(F[L,"mlp","neurons","float"]["kl"]); cc=float((f1.get((L,"mlp","neurons","coded")) or F[L,"mlp","neurons","coded"])["kl"]); s=cc/c   # blocks 0-3: first position restored
        e1=E(L,plan(1.0)); e=E(L,plan(b)); m+=s*(f*e/e1+(c-f)*(1-e)/(1-e1))
        c=float(F[L,"attn","product","coded"]["kl"]); f=float(F[L,"attn","product","float"]["kl"]); cc=float((f1.get((L,"attn","product","coded")) or F[L,"attn","product","coded"])["kl"]); s=cc/c
        T=lambda b:sum(tail(t,L,rank(b,t)) for t in "vo"); a+=s*(f*T(b)/T(1.0)+(c-f))
    tot[b]=(m,a); print(f"{b}: kept {plan(b)} ranks {[rank(b,t) for t in 'qkvo']}  S mlp {m:.3f} attn {a:.3f} total {m+a:.3f}")
