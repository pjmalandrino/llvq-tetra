"""Two-factor probe. ln(K1/K0) = a + b x, x = sum over groups of ln(|U|^2/|V|^2) on the typical inherited error; K1 = K0 exp(a + b x). Fitted on the seven Q06 kinds, applied to the second model. usage: fit.py [p]"""
import numpy as np,sys
from scipy.stats import spearmanr
KD="neurons product rdel gaus rdelr gausr mirror".split()
def read(w):
    s=np.load(f"s1_{w}.npz"); p=np.load(f"pb_{w}.npz"); r={}
    for k in KD:
        if k+"_ty" not in p: continue
        t=p[k+"_ty"]; S=s["at"][1:].sum()+s["K_"+k].sum(); st=p[k+"_st"]; wt=s["K_"+k][1::2]; q=p[k+"_q"]
        r[k]=dict(S=S,K0=float(p[k+"_K0"]),x=float(np.log(t[2:,1]/t[2:,0]).sum()),c1=float((st[1::2,0]*wt).sum()/wt.sum()),rho=float((st[1::2,2]*wt).sum()/wt.sum()),J=float((st[1::2,5]*wt).sum()/wt.sum()),q=q[:,0].sum()/q[:,1].sum())
    return r
Q=read("q"); J=np.load("jt_q.npz"); K1={k:float(J[k+"_all"]) for k in KD}; x=np.array([Q[k]["x"] for k in KD]); y=np.array([np.log(K1[k]/Q[k]["K0"]) for k in KD]); b,a=np.polyfit(x,y,1)
def pred(r): return {k:r[k]["K0"]*np.exp(a+b*r[k]["x"]) for k in r}
kap=lambda k:K1[k]/Q[k]["S"]
if __name__=="__main__":
    print("a",a,"b",b); P=pred(Q); loo={}
    for i,k in enumerate(KD): m=np.arange(7)!=i; bb,aa=np.polyfit(x[m],y[m],1); loo[k]=Q[k]["K0"]*np.exp(aa+bb*x[i])
    for k in KD: print(f"{k:8s} S' {Q[k]['S']:.4f} K0 {Q[k]['K0']:.3f} K0/S {Q[k]['K0']/Q[k]['S']:.2f} x {Q[k]['x']:+.3f} K1 {K1[k]:.4f} K1/S {kap(k):.3f} K1/K0 {K1[k]/Q[k]['K0']:.3f} | fit {P[k]:.3f} {100*(P[k]/K1[k]-1):+.1f}% left out {100*(loo[k]/K1[k]-1):+.1f}% | c1 {Q[k]['c1']:+.3f} rho {Q[k]['rho']:.3f} J {Q[k]['J']:.3f} quarter {Q[k]['q']:.3f}")
    z=[kap(k) for k in KD]
    for nm,f in (("c1",lambda r:r["c1"]),("|c1|",lambda r:abs(r["c1"])),("rho",lambda r:r["rho"]),("J typical",lambda r:r["J"]),("K0/S",lambda r:r["K0"]/r["S"]),("x",lambda r:r["x"]),("quarter",lambda r:r["q"])): print("Spearman with joint/S'",nm,round(spearmanr([f(Q[k]) for k in KD],z)[0],3))
    print("Spearman two-factor / S'",spearmanr([P[k]/Q[k]["S"] for k in KD],z)[0])
    if len(sys.argv)>1:
        p=read("p"); P=pred(p); print("PLEIAS from singles and probe")
        for k in p: print(f"{k:8s} S' {p[k]['S']:.4f} K0 {p[k]['K0']:.3f} x {p[k]['x']:+.3f} c1 {p[k]['c1']:+.3f} rho {p[k]['rho']:.3f} J {p[k]['J']:.3f} | PROBE {P[k]:.4f} | RIVAL (ratio of Q06) {kap(k)*p[k]['S']:.4f}")
