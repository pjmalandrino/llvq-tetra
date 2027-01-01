"""Scores PREDICTIONS.md on synth2/d (read only)."""
import numpy as np, hashlib
from pathlib import Path
Dd=Path("/Users/pjmalandrino/llvq-sub1bit-runs/synth2/d"); H=Path(__file__).parent.parent
assert hashlib.sha256((H/"PREDICTIONS.md").read_bytes()).hexdigest() in (H/"PREDICTIONS.sha256").read_text()
AR="rtn2 rtn3 rtn4 gptqh8 neurons product mirror gaus".split(); C="k disp scale a_med a_w c c_held c_null ratio ratio_null lam nu r2 c_staticQ dh".split(); ix={n:i for i,n in enumerate(C)}
M={a:np.load(Dd/f"mem_T_{a}.npz")["rows"] for a in AR}; B={a:np.load(Dd/f"mem_T_{a}.npz")["bins"] for a in AR}
def sel(a,disp,scale,odd=None):
    r=M[a]; r=r[(r[:,1]==disp)&(r[:,2]==scale)&(r[:,0]>=2)]; return r if odd is None else r[r[:,0]%2==odd]
col=lambda r,n:r[:,ix[n]]; rk=lambda v:np.argsort(np.argsort(v)); sp=lambda x,y:float(np.corrcoef(rk(x),rk(y))[0,1]); rms=lambda x:float(np.sqrt(np.mean(np.square(x)))); R=lambda x:np.round(x,3).tolist()
six="rtn3 rtn4 gaus neurons product gptqh8".split()
def com(a,odd):
    r=sel(a,0 if a=="rtn3" and not len(sel(a,1,1.)) else 1,1.,odd); return r[np.argsort(r[:,0])]
print("rows",{a:(M[a].shape,sorted(set(M[a][:,1])),sorted(set(M[a][:,2]))) for a in AR}); CM={o:{a:com(a,o) for a in six} for o in (0,1)}
for o in (0,1):
    ks=set.intersection(*[set(CM[o][a][:,0]) for a in six]); CM[o]={a:r[np.isin(r[:,0],list(ks))] for a,r in CM[o].items()}
m=CM[1]; at=CM[0]; print("groups common",len(m["rtn3"]),len(at["rtn3"]))
d=col(m["gptqh8"],"c")-col(m["rtn3"],"c"); print("P1 rms",rms(d),"median",np.median(d))
for nm,q,L in (("P2 MLP six",m,six),("   MLP near-isotropic + GPTQ",m,["rtn3","rtn4","gaus","gptqh8"]),("   attention rtn3 rtn4 neurons",at,["rtn3","rtn4","neurons"])):
    c=np.log(np.clip([col(q[a],"c") for a in L],.005,None)); r=.5*np.log([col(q[a],"ratio") for a in L]); s=[np.median(x.std(0)) for x in (c,r,c-r)]; print(nm,"sd ln c, ln r, ln rho",R(s),"ratios",R([s[1]/s[0],s[2]/s[0]]))
ra=lambda q,a:np.median(col(q[a],"ratio")/col(q["rtn3"],"ratio"))
print("P3 MLP r2 over rounding",{a:R(ra(m,a)) for a in six},"attention",{a:R(ra(at,a)) for a in six}); print("   medians MLP c, r2, kappa",{a:R([np.median(col(m[a],"c")),np.median(col(m[a],"ratio")),np.median((col(m[a],"ratio")-col(m[a],"c")**2)/(1-col(m[a],"c")**2))]) for a in six},"a",R(np.median(col(m["rtn3"],"a_w"))))
def forms(c,a,y):      # one constant each, least squares on r2
    u=1-c**2; k=(u*(y-c**2)).sum()/(u*u).sum(); n=(a*(y-1)).sum()/(a*a).sum(); return rms(c**2+k*u-y),rms(1+n*a-y),k,n
for tag,src in (("P4",None),("P5",B)):
    n=[0,0]
    for a in AR:
        o_=[]
        for odd in (0,1):
            E=[]
            for k in sorted(set(M[a][:,0])):
                if k%2!=odd or k<2: continue
                if src is None: r=M[a][(M[a][:,0]==k)&(M[a][:,1]==0)]; x=(col(r,"c"),col(r,"a_w"),col(r,"ratio"))
                else: r=B[a][(B[a][:,0]==k)&(B[a][:,1]==0)&(B[a][:,2]==1)]; x=(r[:,4],r[:,3],r[:,5])
                if len(x[0])>2: E.append(forms(*x))
            E=np.array(E); q=[rms(E[:,0]),rms(E[:,1])]; me=np.median(E[:,1]/E[:,0]); o_.append((R(q),"ratio",round(q[1]/q[0],2),"median ratio",round(me,2))); n[odd]+=q[1]/q[0]>=(1.5 if (tag=="P5" or odd) else 1.2)
        print(tag,a,"rms kappa form, nu form | attention",*o_[0],"| MLP",*o_[1])
    print(tag,"arms passing: attention",n[0],"MLP",n[1])
y=at["rtn3"]; print("P6a Spearman",sp(col(y,"ratio"),col(y,"ratio_null")),"n",len(y)); y=m["rtn3"]; print("P6b share",np.mean(col(y,"ratio")>col(y,"ratio_null")),"medians",np.median(col(y,"ratio")),np.median(col(y,"ratio_null")),"| attention share",np.mean(col(at["rtn3"],"ratio")>col(at["rtn3"],"ratio_null")))
for a in ("rtn4","rtn3","gptqh8","rtn2","neurons"): print("P7",a,{s:[R(np.median(col(sel(a,0,s,o),n))) for o in (0,1) for n in ("a_w","c","ratio")] for s in (.25,.5,1.,2.,4.)},"(attention a c r2, MLP a c r2)")
k0=lambda p:1-np.arccos(np.clip(p,-1,1))/np.pi; w8=[0,0]
def cn(a,disp,scale):
    q=np.load(Dd/f"cN_T_{a}.npy"); q=q[(q[:,1]==disp)&(q[:,2]==scale)&(q[:,0]%2==1)]; r={int(x[0]):x for x in M[a][(M[a][:,1]==disp)&(M[a][:,2]==scale)]}; q=np.array([x for x in q if int(x[0]) in r]); return q[:,3],q[:,4],np.array([r[int(x[0])] for x in q]) if len(q) else None
for a in ("rtn4","rtn3","gaus"):
    for disp,dn in ((0,"own"),(1,"common"),(2,"isotropic")):
        try: n1,n2,r=cn(a,disp,1.)
        except IndexError: print("P8",a,dn,"no rows"); continue
        c=col(r,"c"); f=(2*n2+n1**2*k0(n1))/3; n12=(n1+n2)/2; w8[0]+=rms(f-c)<rms(n12-c); b=np.mean(f-c),np.mean(n12-c); w8[1]+=0<b[0]<=.5*b[1]
        print("P8",a,dn,"n",len(c),"rms cT",R(rms(f-c)),"n12",R(rms(n12-c)),"n2",R(rms(n2-c)),"| bias cT, n12",R(b),"| Spearman cT",R(sp(f,c)),"n1",R(sp(n1,c)),"a",R(sp(-col(r,"a_w"),c)),"| medians n1 n2 c",R([np.median(n1),np.median(n2),np.median(c)]),"| P10 ln c/ln n1",R(np.median(np.log(np.clip(c,.005,None))/np.log(np.clip(n1,.01,.999)))))
print("P8 cells",w8); src="rtn3"
try: cn("rtn3",1,1.)
except IndexError: src="rtn4"
X=[cn(src,1,s) for s in (.5,1.)]; n1=np.concatenate([x[0] for x in X]); c=np.concatenate([col(x[2],"c") for x in X]); aw=np.concatenate([col(x[2],"a_w") for x in X]); mg=np.linspace(.3,8,400); lg=np.geomspace(.02,50,600); m_=mg[np.argmin([rms(n1**q-c) for q in mg])]; l_=lg[np.argmin([rms(1/(1+q*aw)-c) for q in lg])]
i1,i2,ir=cn(src,2,1.); ci=col(ir,"c"); e=rms(i1**m_-ci),rms(1/(1+l_*col(ir,"a_w"))-ci); print("P9 arm",src,"m",m_,"lam",l_,"rms on common",R([rms(n1**m_-c),rms(1/(1+l_*aw)-c)]),"on isotropic: turn, a",R(e),"ratio",R(e[0]/e[1]))
z=np.load(Dd/"mem_R_rtn3.npz")["rows"]; o=z[(z[:,1]==0)&(z[:,2]==1)&(z[:,0]>=2)]; kp=lambda r:(col(r,"ratio")-col(r,"c")**2)/(1-col(r,"c")**2); v=z[(z[:,1]==0)&(z[:,4]>=.02)&(z[:,4]<=2)]; la=lg[np.argmin([rms(1/(1+q*v[:,4])-v[:,5]) for q in lg])]
print("P11 twin R rtn3: attention, MLP: r2",[R(np.percentile(col(o[o[:,0]%2==j],"ratio"),(25,50,75))) for j in (0,1)],"c",[R(np.median(col(o[o[:,0]%2==j],"c"))) for j in (0,1)],"lam-free c",[R(np.median(col(o[o[:,0]%2==j],"c_null"))) for j in (0,1)],"kappa",[R(np.median(kp(o[o[:,0]%2==j]))) for j in (0,1)],"a",[R(np.median(col(o[o[:,0]%2==j],"a_w"))) for j in (0,1)],"lam_arm",R(la),"n",len(v))
n12_=0
for a in AR:
    t=np.load(Dd/f"true_T_{a}.npz")["rows"]; s={int(x[0]):x for x in sel(a,0,1.)}; t=np.array([x for x in t if int(x[0]) in s]); sr=np.array([s[int(x[0])][ix["ratio"]] for x in t]); out=[]
    for j in (0,1):
        q=t[:,0]%2==j; er=rms(np.log(sr[q]/t[q,5])),rms(np.log(np.clip(t[q,6],.05,None)/t[q,5])); out.append(R([np.median(t[q,5]),np.median(sr[q]),np.median(t[q,6]),*er,er[1]/er[0]]))
    n12_+=out[0][-1]>=1.5; print("P12",a,"true, single reading, 1+nu a | rms ln reading, rms ln formula, ratio: attention",out[0],"MLP",out[1])
print("P12 arms",n12_)
for o in (0,1): x,y=sel("rtn4",0,.25,o),sel("rtn4",0,.5,o); print("P13",("attention","MLP")[o],R(np.percentile((1-col(y,"c"))/(1-col(x,"c")),(25,50,75))),"1-c at .25",R(np.median(1-col(x,"c"))))
