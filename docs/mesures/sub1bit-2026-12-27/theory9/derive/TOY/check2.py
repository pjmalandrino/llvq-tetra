import sys; from pathlib import Path; H0=Path(__file__).parent
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec((H0/"check.py").read_text())
assert hashlib.sha256((H/"PREDICTIONS-2.md").read_bytes()).hexdigest() in (H/"PREDICTIONS.sha256").read_text()
def CN(net,a,disp,scale,odd):
    q=np.load(Dd/f"cN_{net}_{a}.npy"); q=q[(q[:,1]==disp)&(q[:,2]==scale)&(q[:,0]%2==odd)]; mm=np.load(Dd/f"mem_{net}_{a}.npz")["rows"]; r={int(x[0]):x for x in mm[(mm[:,1]==disp)&(mm[:,2]==scale)]}; q=np.array([x for x in q if int(x[0]) in r and x[0]>=2])
    return (None,)*3 if not len(q) else (q[:,3],q[:,4],np.array([r[int(x[0])] for x in q]))
cT=lambda n1,n2:(2*n2+n1**2*k0(n1))/3; l_fit=lambda aw,c:lg[np.argmin([rms(1/(1+q*aw)-c) for q in lg])]
for net in "RG":
    for f in sorted(Dd.glob(f"mem_{net}_*.npz")):
        a=f.stem.split("_")[2]; z=np.load(f)["rows"]; o=z[(z[:,1]==0)&(z[:,2]==1)&(z[:,0]>=2)]; q=z[(z[:,1]==0)&(z[:,0]%2==1)&(z[:,4]>.02)&(z[:,4]<.5)]
        print(net,a,"own: attention, MLP medians a c r2 r2free",[R([np.median(o[o[:,0]%2==j][:,ix[n]]) for n in ("a_w","c","ratio","ratio_null")]) for j in (0,1)],"| Q3 MLP small a: n",len(q),"lam",R(np.median((1/q[:,5]-1)/q[:,4])) if len(q) else None)
        if not (Dd/f"cN_{net}_{a}.npy").exists(): print("   no cN file yet"); continue
        for disp,s in ((0,1.),(1,.5),(1,1.),(2,1.)):
            for odd in (1,0):
                n1,n2,r=CN(net,a,disp,s,odd)
                if n1 is None: continue
                c=col(r,"c"); print("  Q1/Q2",net,a,"disp",disp,s,"MLP" if odd else "attn","rms cT",R(rms(cT(n1,n2)-c)),"n12",R(rms((n1+n2)/2-c)),"medians n1 n2 cT c r2",R([np.median(v) for v in (n1,n2,cT(n1,n2),c,col(r,"ratio"))]))
for a in ("rtn2","gptqh8","rtn3","rtn4","neurons","product","gaus"):
    n1,n2,r=CN("T",a,0,1.,1); c=col(r,"c"); l=l_fit(col(r,"a_w"),c); print("Q4",a,"MLP own rms n1^2.96",R(rms(np.clip(n1,0,None)**2.96-c)),"best lam curve",R(rms(1/(1+l*col(r,"a_w"))-c)),"lam",R(l),"cT",R(rms(cT(n1,n2)-c)),"best m",R(mg[np.argmin([rms(np.clip(n1,0,None)**q-c) for q in mg])]))
for a in ("rtn4","neurons"):
    X=[CN("T",a,1,s,0) for s in (.5,1.)]; n1=np.concatenate([x[0] for x in X]); r=np.concatenate([x[2] for x in X]); c=col(r,"c"); m_=mg[np.argmin([rms(n1**q-c) for q in mg])]; l=l_fit(col(r,"a_w"),c); i1,_,ir=CN("T",a,2,1.,0); print("Q5 attention",a,"m",R(m_),"lam",R(l),"fit rms",R([rms(n1**m_-c),rms(1/(1+l*col(r,"a_w"))-c)]),"isotropic rms",R([rms(i1**m_-col(ir,"c")),rms(1/(1+l*col(ir,"a_w"))-col(ir,"c"))]))
print("POST HOC. energy: ln r2 against ln of the block's own output energy ratio, over groups and scales .25 to 4 (own)")
for a in ("rtn3","rtn4","gptqh8","gaus","neurons"):
    for o in (0,1):
        r=M[a][(M[a][:,1]==0)&(M[a][:,0]%2==o)&(M[a][:,0]>=2)]; x,y=np.log(col(r,"ratio_null")),np.log(col(r,"ratio")); print("  ",a,("attn","MLP")[o],"Spearman",R(sp(x,y)),"slope",R(float((x*y).sum()/(x*x).sum())),"rms of ln r2 - ln r2free",R(rms(y-x)),"rms ln r2",R(rms(y)))
print("POST HOC. inside one displacement (own, scale 1): energy-of-r2 rms over deciles, one number a group: constant r2, kappa form, nu form with v3's own nu, medians over groups")
for a in AR:
    o_=[]
    for o in (0,1):
        E=[]
        for k in sorted(set(M[a][:,0])):
            if k%2!=o or k<2: continue
            r=B[a][(B[a][:,0]==k)&(B[a][:,1]==0)&(B[a][:,2]==1)]; g=M[a][(M[a][:,0]==k)&(M[a][:,1]==0)&(M[a][:,2]==1)]
            if len(r)<5 or not len(g): continue
            g=g[0]; kp_=(g[8]-g[5]**2)/(1-g[5]**2); E.append([rms(g[8]-r[:,5]),rms(r[:,4]**2+kp_*(1-r[:,4]**2)-r[:,5]),rms(1+g[11]*r[:,3]-r[:,5])])
        o_.append(R(np.median(E,0)))
    print("  ",a,"attention",o_[0],"MLP",o_[1])
print("POST HOC. deciles of a, attention, own scale 1, median over groups: a, c, r2"); 
for a in ("rtn3","rtn4","gptqh8"):
    r=B[a]; r=r[(r[:,1]==0)&(r[:,2]==1)&(r[:,0]%2==0)&(r[:,0]>=2)].reshape(-1,10,7); print("  ",a,*[R(np.median(r[:,:,j],0)) for j in (3,4,5)])
