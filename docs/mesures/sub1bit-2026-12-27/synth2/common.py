"""The same displacement for all quantizers (law stream of T rtn3, x .5 and 1): lam and group-by-group agreement. usage: common.py net ref kinds"""
from lamarm import *
net,ref,ks=sys.argv[1],sys.argv[2],sys.argv[3].split(",")
def tab(k):
    r=np.load(S/f"d/mem_{net}_{k}.npz")["rows"]; r=r[np.isin(r[:,2],(.5,1))&(r[:,1]==(0 if k==ref else 1))]; return {(int(x[0]),x[2]):x for x in r}
T0=tab(ref)
for k in [ref]+ks:
    t=tab(k); K=[q for q in T0 if q in t and .02<=t[q][4]<=2 and .02<=T0[q][4]<=2]; a=np.array([t[q][4] for q in K]); c=np.array([t[q][5] for q in K]); c0=np.array([T0[q][5] for q in K]); n=np.array([t[q][7] for q in K]); odd=np.array([q[0]%2 for q in K]); f=lambda m:fit(a[m],c[m])[0]
    print(f"{net} {k:8s} n {len(K)} lam {fit(a,c)[0]:.2f} attn {f(odd==0):.2f} mlp {f(odd==1):.2f} rms {fit(a,c)[1]:.3f} | c minus c of {ref}: median {np.median(c-c0):+.3f} rms {np.sqrt(((c-c0)**2).mean()):.3f} corr {np.corrcoef(c,c0)[0,1]:.3f} | lam-free rms {np.sqrt(((c-n)**2).mean()):.3f}")
