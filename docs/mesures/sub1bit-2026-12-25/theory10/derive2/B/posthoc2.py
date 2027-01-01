"""POST HOC. (1) the same quadruplet in two contexts: the operators A_k of the gated groups are the same matrices. (2) small against half contexts. (3) is the position-level deficit of DIRECT shared by GN?
Position level: rms over nodes, windows, positions. Windows resampled (4,000), panels fixed. (4) ridge arithmetic on a power-law spectrum (estimated, no data)."""
import numpy as np
from pathlib import Path
T=Path(__file__).resolve().parents[2]; a=np.load(T/"frozen/s1.npz")["O"]; b=np.load(T/"frozen/s2.npz")["O"]; ids=[str(i) for i in np.load(T/"frozen/s1.npz")["ids"]]
f=dict(DIR=lambda O:O[...,1]-O[...,2],GN=lambda O:O[...,0],FIX=lambda O:O[...,2]); IX=np.random.default_rng(5).integers(0,16,(4000,16))
E={k:((g(a)**2).mean((1,3)),(g(b)**2).mean((1,3))) for k,g in f.items()}                       # panel x window energies, real, map
rt=lambda k,I=None:np.sqrt((E[k][1] if I is None else E[k][1][:,I]).mean(1)/(E[k][0] if I is None else E[k][0][:,I]).mean(1))
bs={k:np.array([rt(k,I) for I in IX]) for k in f}; ci=lambda x:"[%.2f, %.2f]"%tuple(np.percentile(x,[2.5,97.5]))
print("rms ratio map/real at position level, by panel"); [print(" ",p,*(f"{k} {rt(k)[i]:.2f} {ci(bs[k][:,i])}" for k in f)) for i,p in enumerate(ids)]
i=ids.index; sm=np.array([p[-1]=="s" for p in ids])
for q in ("q15","q07"): 
    for k in f: print(q,k,"small",round(rt(k)[i(q+"s")],2),"half",round(rt(k)[i(q+"h")],2),"small/half",round(rt(k)[i(q+"s")]/rt(k)[i(q+"h")],2),ci(bs[k][:,i(q+"s")]/bs[k][:,i(q+"h")]))
gm=lambda x:np.exp(np.log(x).mean(-1))
for k in f: print(k,"geometric mean small (8)",round(gm(rt(k)[sm]),2),ci(gm(bs[k][:,sm])),"half (4)",round(gm(rt(k)[~sm]),2),ci(gm(bs[k][:,~sm])),"all",round(gm(rt(k)),2),ci(gm(bs[k])))
print("DIR ratio over GN ratio, geometric mean",round(gm(rt("DIR"))/gm(rt("GN")),2),ci(gm(bs["DIR"])/gm(bs["GN"])),"correlation of log ratios over panels",round(np.corrcoef(np.log(rt("DIR")),np.log(rt("GN")))[0,1],2))
print("\nridge arithmetic, estimated: clean output spectrum i^-a with participation ratio PR, D = 1024, penalty .01 of the mean; response spectrum aligned, i^-b with PR_r = 45")
i_=np.arange(1,1025.); pr=lambda s:s.sum()**2/(s**2).sum()
def sol(t): 
    lo,hi=0,6
    for _ in range(60): m=(lo+hi)/2; lo,hi=(m,hi) if pr(i_**-m)>t else (lo,m)
    return i_**-lo,lo
R_,rb=sol(45)
for t in (5,14,45,100): s,al=sol(t); k=s/(s+.01*s.mean()); print(f"  PR {t}: exponent {al:.2f}, share of the aligned response kept by the ridge {(k*R_).sum()/R_.sum():.3f}, of an isotropic response {k.mean():.3f}")
