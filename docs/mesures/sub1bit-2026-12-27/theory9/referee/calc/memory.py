"""Referee: what 'same memory whatever the coder' and 'the probe predicts the assembly' hold once simple structure is removed."""
import numpy as np
from pathlib import Path
S=Path("/Users/pjmalandrino/llvq-sub1bit-runs/synth2/d"); ks=["rtn3","rtn4","neurons","product","gaus","gptqh8"]; T={}
for k in ks: r=np.load(S/f"mem_T_{k}.npz")["rows"]; r=r[(r[:,2]==1)&(r[:,1]==(0 if k=="rtn3" else 1))]; T[k]={int(x[0]):x for x in r}
rk=lambda v:np.argsort(np.argsort(v)).astype(float); sp=lambda x,y:np.corrcoef(rk(x),rk(y))[0,1]
def ac1(x): x=x-x.mean(); return float((x[1:]*x[:-1]).sum()/(x*x).sum())
G=[g for g in T["rtn4"] if all(g in T[k] for k in ks)]
for od,nm,kk in ((1,"MLP",ks),(0,"attention (3 distinct codings)",["rtn3","rtn4","product"])):
    g=[x for x in G if x%2==od]; c=np.array([[T[k][x][5] for k in kk] for x in g]); e=np.array([[T[k][x][8] for k in kk] for x in g]); a=np.array([T["rtn3"][x][4] for x in g]); t=np.array([T["rtn3"][x][14] for x in g]); n0=np.array([T["rtn3"][x][7] for x in g])
    print("\n##",nm,"groups",len(g)); print("block: t, a, c by coder",kk)
    for i,x in enumerate(g): print("  ",x//2,round(t[i],3),round(a[i],2),c[i].round(3).tolist())
    w=lambda y:float(np.sqrt(y.var(1,ddof=1).mean())); ac=lambda y:float(y.mean(1).std(ddof=1))
    print("within, across, all blocks",round(w(c),3),round(ac(c),3)); 
    for lo in (3,6,9): m=np.array(g)//2>=lo; print(f" blocks {lo} on: within {w(c[m]):.3f} across {ac(c[m]):.3f} mean c {c[m].mean():.3f} within/mean {w(c[m])/c[m].mean():.2f}")
    L=np.log(np.clip(c,1e-3,None)); print(" ln c: within",round(w(L),3),"across",round(ac(L),3),"| ln r2: within",round(w(np.log(e)),3),"across",round(ac(np.log(e)),3))
    N=[kk.index(k) for k in kk if k in("rtn3","rtn4","gaus","gptqh8")]; print(" ordinary-like coders only: within c",round(w(c[:,N]),3),"ln c",round(w(L[:,N]),3))
    print(" median over groups of c(coder)/c(rtn3)",{k:round(float(np.median(c[:,i]/c[:,0])),3) for i,k in enumerate(kk)},"| of r2 ratio",{k:round(float(np.median(e[:,i]/e[:,0])),3) for i,k in enumerate(kk)})
    # structure: isotonic (monotone) in t
    def iso(x,y):
        o=np.argsort(x); v=[[y[i],1.] for i in o]; s=[]
        for b in v:
            s.append(b[:])
            while len(s)>1 and s[-2][0]<s[-1][0]: q=s.pop(); p=s.pop(); s.append([(p[0]*p[1]+q[0]*q[1])/(p[1]+q[1]),p[1]+q[1]])
        f=np.concatenate([[b[0]]*int(b[1]) for b in s]); r=np.empty(len(x)); r[o]=f; return r
    M=c.mean(1)
    for nn,x in (("turn t",t),("a",a),("lam-free curve",-n0)): f=iso(x,M); print(f" monotone fit of mean c on {nn}: residual sd {np.std(M-f):.3f} of {np.std(M):.3f}, R2 {1-np.var(M-f)/np.var(M):.2f}")
    f=1/(1+np.array([T['rtn3'][x][4] for x in g])*1.55); print(" lag-1 autocorrelation over depth of mean c",round(ac1(M),2),"-> effective groups about",round(len(g)*(1-ac1(M))/(1+ac1(M)),1))
print("\n== probe against assembly, T arms: rms over groups; competitors = lam-free curve at the assembly's own stream, and mean c of kind")
for k in "rtn2 rtn3 rtn4 gptqh8 neurons product mirror gaus".split():
    M=np.load(S/f"mem_T_{k}.npz")["rows"]; M={int(r[0]):r for r in M[(M[:,1]==0)&(M[:,2]==1)]}; tr=np.load(S/f"true_T_{k}.npz")["rows"]; gg=[r for r in tr if int(r[0]) in M]
    for od,nm in ((0,"attn"),(1,"MLP")):
        q=np.array([[M[int(r[0])][5],r[3],r[4],r[7],M[int(r[0])][8],r[5],r[6],M[int(r[0])][4],r[2]] for r in gg if r[0]%2==od]); rm=lambda x:float(np.sqrt((x**2).mean()))
        print(f"{k:8s}{nm:5s} c: probe-true rms {rm(q[:,0]-q[:,1]):.3f} (bias {np.mean(q[:,0]-q[:,1]):+.3f}), v3 formula {rm(q[:,2]-q[:,1]):.3f}, lam-free {rm(q[:,3]-q[:,1]):.3f}, constant {np.std(q[:,1]):.3f} | r2: probe, ln rms {rm(np.log(q[:,4]/q[:,5])):.2f} bias {np.mean(np.log(q[:,4]/q[:,5])):+.2f}, formula {rm(np.log(np.clip(q[:,6],1e-2,None)/q[:,5])):.2f} bias {np.mean(np.log(np.clip(q[:,6],1e-2,None)/q[:,5])):+.2f}, none (r2=1) {rm(np.log(q[:,5])):.2f} | a probe/true median {np.median(q[:,7]/q[:,8]):.2f}")
z=np.load(S/"swap_T_rtn3.npz",allow_pickle=True); print("\nswap",{k:z[k].shape for k in z.files},[str(z[k])[:200] for k in z.files if z[k].dtype.kind in "UO"])
