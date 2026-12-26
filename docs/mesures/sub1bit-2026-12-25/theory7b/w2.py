"""Witness 2: five kinds of MLP error at identical maps, attention unchanged. CPU. usage: w2.py kind [kind ...]"""
from w1 import *
from pathlib import Path
A=Set(XA); B=Set(XB); D=groups(sorted(SPL[w].glob("*.coded.safetensors"))); r=np.load(OUT/"w1_ref.npz"); sA,sB=r["sA"],r["sB"]; ML=range(1,N,2)
def zero(x): 
    o=np.ones(N); o[ML]=x[ML]; return o
W7=R/"theory7a"/"w"
def seven(c):
    G={}
    for l in range(n):
        p=list(W7.rglob(f"{l:02d}.mlp.{c}.safetensors")); assert len(p)==1,(l,c,p)
        G[2*l+1]={t:x.float() for t,x in load_file(str(p[0])).items()}
    return G
def rdel():
    g=torch.Generator().manual_seed(0); G={}
    for l in range(n): d=org.layers[l].mlp.down_proj.weight.data; q=torch.randperm(d.shape[1],generator=g)[:d.shape[1]//2]; x=d.clone(); x[:,q]=0; G[2*l+1]={"down":x,**{t:org.layers[l].get_submodule(ch.PATHS[t]).weight.data for t in ("up","gate")}}
    return G
def gaus():
    g=torch.Generator().manual_seed(0); G={}
    for l in range(n):
        G[2*l+1]={}
        for t in ("up","gate","down"): x=org.layers[l].get_submodule(ch.PATHS[t]).weight.data; z=torch.randn(x.shape,generator=g); G[2*l+1][t]=x+.3*z*x.norm()/z.norm()
    return G
for kind in sys.argv[1:]:
    X=D if kind=="ref" else {**{k:v for k,v in D.items() if k%2==0},**{"neu2":lambda:seven("neurons"),"prod":lambda:seven("product"),"rdel":rdel,"gaus":gaus}[kind]()}
    load(X); A.e.clear(); B.e.clear(); AMP[:]=[1.]*N
    a=np.ones(N); KA=sA.copy(); KB=sB.copy()
    if kind!="ref":
        Q={k:X[k] for k in ML}; t=np.where(np.arange(N)%2==1,sA,np.nan); a_,K_,_=match(A,Q,t,1.,kind); a[ML]=a_[ML]; KA[ML]=K_[ML]
        for k in ML:
            setg(X,k,a[k])
            if abs(np.log(KA[k]/sA[k]))>.01: a[k]*=(sA[k]/KA[k])**.5; setg(X,k,a[k]); KA[k]=A.single(k)[0]
            KB[k]=B.single(k)[0]
    for k in range(N): setg(X,k,a[k])
    J={}
    for nm,sel in (("all",None),("mlp",set(ML))): J[nm]=(A.joint(sel),B.joint(sel))
    say(f"{kind:5s} singles/ref on A min {np.nanmin(KA/sA):.3f} max {np.nanmax(KA/sA):.3f} | S_A {KA.sum():.4f} ({sA.sum():.4f}) S_B {KB.sum():.4f} ({sB.sum():.4f}) | joint A {J['all'][0][0]:.4f} B {J['all'][1][0]:.4f} | mlp only A {J['mlp'][0][0]:.4f} B {J['mlp'][1][0]:.4f} (S mlp A {KA[ML].sum():.4f} B {KB[ML].sum():.4f}) | amp",np.round(a[ML],2).tolist(),"| B windows",np.round(J['all'][1][1],3).tolist())
    np.savez(OUT/f"w2_{kind}.npz",a=a,KA=KA,KB=KB,JA=J["all"][0][0],JB=J["all"][1][0],wJA=J["all"][0][1],wJB=J["all"][1][1],MA=J["mlp"][0][0],MB=J["mlp"][1][0])
