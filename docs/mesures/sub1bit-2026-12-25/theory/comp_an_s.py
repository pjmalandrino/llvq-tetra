from common import *
z=np.load(H/"compose_smol.npz"); w=slice(0,6); k=lambda n:z[n][w,0].mean(); c=lambda n:z[n][w,1].mean(); one=lambda L,g:k(f"1 {L} {g} coded")
al=[(L,g) for L in range(32) for g in ("mlp","attn")]; S=sum(one(*x) for x in al); print("S here",S.round(4),"CE sum",sum(c(f"1 {L} {g} coded") for L,g in al).round(3),"J",k("J coded all").round(4),"J/S",(k("J coded all")/S).round(3))
for i in range(6): print(" window",i,"J/S",(z["J coded all"][i,0]/sum(z[f"1 {L} {g} coded"][i,0] for L,g in al)).round(3),end="")
print()
for n in z.files:
    if n.startswith("J coded blocks"):
        lo,hi=map(int,n.split()[-1].split("-")); s=sum(one(L,g) for L in range(lo,hi+1) for g in ("mlp","attn")); print(n,"S",s.round(3),"J",k(n).round(3),"ratio",(k(n)/s).round(3),"CE/KL",(c(n)/k(n)).round(3))
for g in ("mlp","attn"):
    s=sum(one(L,g) for L in range(32)); print(g,"only S",s.round(3),"J",k(f"J coded {g} only").round(3),(k(f"J coded {g} only")/s).round(3))
