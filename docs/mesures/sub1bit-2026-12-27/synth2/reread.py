"""c = <eps,eps'>/|eps|^2, r = |eps'|/|eps|, rho = cos (c = r rho), new = r^2 - c^2, group level, energy-weighted. From d/mem (single groups, train windows) and d/true (assembly, validation, post hoc). numpy only."""
import sys; from lamarm import *; from lamarm import S
q=lambda c,e:(c,np.sqrt(e),c/np.sqrt(e),e-c*c); med=lambda v:f"{np.median(v):.2f}"
arms=[x for x in "T:rtn2 T:rtn3 T:rtn4 T:gptqh8 T:neurons T:product T:mirror T:gaus R:rtn3 G:rtn3 G:rtn4 G:rtn5 R:neurons".split() if (S/f"d/mem_{x.replace(':','_')}.npz").exists()]
print("| arm | kind | c: probe, assembly, v3 | r: probe, assembly, v3 | rho: probe, assembly | new energy: probe, assembly | Spearman probe/assembly: c, r, rho |\n|---|---|---|---|---|---|---|"); rk=lambda v:np.argsort(np.argsort(v)); sp=lambda x,y:f"{np.corrcoef(rk(x),rk(y))[0,1]:.2f}"
for x in arms:
    n,k=x.split(":"); M=np.load(S/f"d/mem_{n}_{k}.npz")["rows"]; M=M[(M[:,1]==0)&(M[:,2]==1)]; f=S/f"d/true_{n}_{k}.npz"; Tt=np.load(f)["rows"] if f.exists() else None
    for od,nm in ((0,"attention"),(1,"MLP")):
        m=M[M[:,0]%2==od]; a=q(m[:,5],m[:,8])
        if Tt is None: print(f"| {n} {k} | {nm} | {med(a[0])} | {med(a[1])} | {med(a[2])} | {med(a[3])} | |"); continue
        t=Tt[Tt[:,0]%2==od]; i=np.isin(m[:,0],t[:,0]); b=q(t[:,3],t[:,5]); print(f"| {n} {k} | {nm} | {med(a[0])}, {med(b[0])}, {med(t[:,4])} | {med(a[1])}, {med(b[1])}, {med(np.sqrt(np.maximum(t[:,6],0)))} | {med(a[2])}, {med(b[2])} | {med(a[3])}, {med(b[3])} | {sp(a[0][i],b[0])}, {sp(a[1][i],b[1])}, {sp(a[2][i],b[2])} |")
print("\nAt the common displacement x1 (stream of T rtn3): spread across coders within a group against spread across groups")
ks=["rtn3","rtn4","neurons","product","gaus","gptqh8"]; T={}
for k in ks: r=np.load(S/f"d/mem_T_{k}.npz")["rows"]; r=r[(r[:,2]==1)&(r[:,1]==(0 if k=="rtn3" else 1))]; T[k]={int(x[0]):x for x in r}
G=[g for g in T["rtn4"] if all(g in T[k] for k in ks)]; od=np.array(G)%2
for nm,o,kk in (("attention, rtn3 rtn4 product",0,["rtn3","rtn4","product"]),("MLP, all six",1,ks)):
    A=np.array([[q(T[k][g][5],T[k][g][8]) for k in kk] for g,z in zip(G,od) if z==o])
    print(nm,{n:dict(within=round(float(np.sqrt(A[:,:,j].var(1,ddof=1).mean())),3),across=round(float(A[:,:,j].mean(1).std(ddof=1)),3),medians=dict(zip(kk,np.median(A[:,:,j],0).round(2).tolist()))) for j,n in enumerate(("c","r","rho","new"))})
