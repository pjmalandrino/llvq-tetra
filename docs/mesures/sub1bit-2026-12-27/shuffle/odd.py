"""Secondary, added by the main session after the 0.6B was read. usage: odd.py model coders. Medians over groups, residual; 95 % bootstrap over groups. Writes odd_<model>.csv"""
import sys; from analyze import *
w=sys.argv[1]; cs=sys.argv[2].split(","); rows=[]; R={}
def med(v,i): v=np.asarray(v); return float(np.median(v)),*np.percentile(np.median(v[i],-1),[2.5,97.5]).tolist()
for c in cs:
    o=load(w,c)
    for z,n in ((1,"MLP"),(0,"attention")):
        ks=sorted({k[0] for k in o if k[0]%2==z}); i=np.random.default_rng(0).integers(0,len(ks),(NB,len(ks)))
        for s in (.25,1.):
            g=lambda nm,f:np.array([o[(k,nm,s,"residual")][f] for k in ks]); x={f"1-rho {nm}":1-g(nm,"c")/np.sqrt(g(nm,"r2")) for nm in KS}
            x.update({f"r2-1 {nm}":g(nm,"r2")-1 for nm in ("d","-d")}); x["odd"]=(g("-d","c")-g("d","c"))/2; x["even"]=1-(g("d","c")+g("-d","c"))/2
            r={a:med(v,i) for a,v in x.items()}; R[(c,n,s)]=r; a,b=x["1-rho d"],x["1-rho iso"]; ob=np.median(x["odd"][i],-1)/np.median(x["even"][i],-1); rb=np.median(a[i],-1)/np.median(b[i],-1)
            r["rho ratio d/iso"]=(r["1-rho d"][0]/r["1-rho iso"][0],*np.percentile(rb,[2.5,97.5]).tolist()); r["odd/even"]=(r["odd"][0]/r["even"][0],*np.percentile(ob,[2.5,97.5]).tolist())
            print(w,c,n,s,"n",len(ks)," | ".join(f"{a} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for a,v in r.items())); rows+=[[w,c,n,s,len(ks),a]+[f"{y:.5g}" for y in v] for a,v in r.items()]
with open(S/f"odd_{w}.csv","w",newline="") as f: y=csv.writer(f); y.writerow("model coder group scale n quantity median lo hi".split()); y.writerows(rows)
def lines(c):
    r=R[(c,"MLP",.25)]; q=r["rho ratio d/iso"][0]; return dict(O1=1/1.5<=q<=1.5,O2=r["r2-1 d"][0]<0<r["r2-1 -d"][0],O3=r["odd"][0]>=2*r["even"][0])
if all(c in cs for c in ("r3","g3i0","one1")):
    L={c:lines(c) for c in ("r3","g3i0","one1")}; print(L); print({l:L["r3"][l] and L["g3i0"][l] for l in ("O1","O2","O3")},"O4",all(L["one1"].values()) and R[("one1","MLP",.25)]["odd"][0]>R[("r3","MLP",.25)]["odd"][0])
