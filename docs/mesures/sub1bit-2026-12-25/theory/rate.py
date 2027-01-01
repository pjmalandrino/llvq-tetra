"""Rate function without a fit: the map at 1.0 b/w (float and coded) + the spectra of the original model -> every other rate. Blocks 3..27."""
import numpy as np; from a1 import M
z=np.load("spec_q06.npz"); ks=z["ks"]; bl=range(3,28); rates=(0.5,0.75,1.0,1.5,2.0)
def Ecut(L,k):
    if k>=3072: return 0.
    return float(np.exp(np.interp(np.log(k),np.log(ks),np.log(z[f"E{L}"]))))
def tail(t,L,r): e=z[f"sv_{t}{L}"]; return e[r:].sum()/e.sum()
def cell(b,L,g,c,k): return M[b][0][L,g,c,k]
P={}; Q={}
for L in bl:
    f=float(cell(1.0,L,"mlp","neurons","float")["kl"]); c=float(cell(1.0,L,"mlp","neurons","coded")["kl"])-f; e1=Ecut(L,1488)
    fa=float(cell(1.0,L,"attn","product","float")["kl"]); ca=float(cell(1.0,L,"attn","product","coded")["kl"])-fa
    rk=lambda b:[int(x) for x in cell(b,L,"attn","product","coded")["rank"].split("/")]
    ta=lambda b:sum(tail(t,L,r) for t,r in zip("qkvo",rk(b)) if t in "vo")
    for b in rates:
        k=int(cell(b,L,"mlp","neurons","coded")["kept"]); e=Ecut(L,k)
        P[L,"mlp",b]=f*e/e1+c*(1-e)/(1-e1); Q[L,"mlp",b]=float(cell(b,L,"mlp","neurons","coded")["kl"])
        P[L,"attn",b]=fa*ta(b)/ta(1.0)+ca; Q[L,"attn",b]=float(cell(b,L,"attn","product","coded")["kl"])
    if L in (3,9,15,20,27): print(L,"measured E float",cell(1.0,L,"mlp","neurons","float")["E"],"computed",round(e1,4),"attn tails",[round(ta(b),3) for b in rates],"measured attn float E",cell(1.0,L,"attn","product","float")["E"])
for g in ("mlp","attn"):
    for b in rates:
        p=np.array([P[L,g,b] for L in bl]); q=np.array([Q[L,g,b] for L in bl])
        print(g,b,f"sum predicted {p.sum():.3f} measured {q.sum():.3f} ({p.sum()/q.sum()-1:+.1%}); per block rms log error {np.log(p/q).std():.3f}, mean {np.log(p/q).mean():+.3f}")
for g in ("mlp",):
    r=np.log([0.4605,0.735,0.982,1.5]) ; A=np.array([[np.polyfit(r,np.log([X[L,g,b] for b in rates[:4]]),1)[0] for X in (P,Q)] for L in bl]); print("per-block exponent predicted vs measured: means",A.mean(0).round(3),"corr",np.corrcoef(A.T)[0,1].round(2), "sd",A.std(0).round(3))
