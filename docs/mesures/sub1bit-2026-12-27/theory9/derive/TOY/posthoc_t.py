"""POST HOC. c and r2 against t (dh = median |d|^2/|h|^2 before the norm) over all scales; interaction energy 1 + r2 - 2c; twin G lines Q2 (energy part), Q3."""
import io,contextlib; from pathlib import Path; H0=Path(__file__).parent
with contextlib.redirect_stdout(io.StringIO()): exec((H0/"check.py").read_text())
P=np.linspace(.2,8,400)
def rows(net,a,o,smax=9.):
    z=np.load(Dd/f"mem_{net}_{a}.npz")["rows"]; return z[(z[:,0]%2==o)&(z[:,0]>=2)&(z[:,2]<=smax)]
for net,a in [("T",x) for x in AR]+[(f.stem.split("_")[1],f.stem.split("_")[2]) for n in "RG" for f in sorted(Dd.glob(f"mem_{n}_*.npz"))]:
    for o in (0,1):
        r=rows(net,a,o); t=col(r,"dh"); c=col(r,"c"); aw=col(r,"a_w"); p=P[np.argmin([rms((1+t)**-q-c) for q in P])]; l=lg[np.argmin([rms(1/(1+q*aw)-c) for q in lg])]; own=(r[:,1]==0)&(r[:,2]==1); iso=r[:,1]==2
        print(net,a,("attn","MLP")[o],"n",len(r),"c=(1+t)^-p: p",R(p),"rms",R(rms((1+t)**-p-c)),"| 1/(1+t) rms",R(rms(1/(1+t)-c)),"| lam curve rms",R(rms(1/(1+l*aw)-c)),"| own: t",R(np.median(t[own])),"c",R(np.median(c[own])),"interaction/source 1+r2-2c",R(np.median((1+col(r,"ratio")-2*c)[own])),"| isotropic p",R(np.median(-np.log(np.clip(c[iso],.01,None))/np.log(1+t[iso]))) if iso.any() else "","| s<=.5: med lam",R(np.median((1/c-1)[r[:,2]<=.5]/aw[r[:,2]<=.5])))
    if net=="G": r=rows("G",a,1); q=(col(r,"a_w")>.02)&(col(r,"a_w")<.5); print("  Q3",a,"n",q.sum(),"lam",R(np.median((1/col(r,"c")[q]-1)/col(r,"a_w")[q]))," Q2 energy: attn",R(np.median(col(rows("G",a,0),"ratio")[(rows("G",a,0)[:,1]==0)&(rows("G",a,0)[:,2]==1)])),"MLP",R(np.median(col(r,"ratio")[(r[:,1]==0)&(r[:,2]==1)])))
print("p a group, own displacement scale 1 only, medians attention, MLP")
for a in AR: print("  ",a,[R(np.percentile(-np.log(np.clip(col(sel(a,0,1.,o),"c"),.005,None))/np.log(1+col(sel(a,0,1.,o),"dh")),(25,50,75))) for o in (0,1)])
