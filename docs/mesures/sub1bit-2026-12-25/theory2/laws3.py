import sys,io,contextlib,numpy as np; sys.path.insert(0,"theory2")
with contextlib.redirect_stdout(io.StringIO()): exec(open("theory2/laws.py").read())
A0=np.array([M[k][1][0] for k in K]); S=X.sum(1); q,s=[0,1,2,3],[4,5,6,7]; W=1/y
def fit(Z,i): return np.linalg.lstsq(Z[i]*W[i,None],y[i]*W[i],rcond=None)[0]
al=list(range(8))
for nm,Z in (("law A: S_mlp, S_attn",X),("law B: S minus attn0, attn0",np.c_[S-A0,A0]),("one constant",S[:,None])):
    for lab,f in (("map rate",(1,1)),("run rate",(.975,.937))):
        Y=Z*np.array([f[0]]*4+[f[1]]*4)[:,None]; b=fit(Y,al); e=Y@b/y-1; bs=fit(Y,s) if nm!="one constant" else None
        print(nm,lab,"const",b.round(3),"resid",e.round(3),"rms",np.sqrt((e**2).mean()).round(3),"| Q fit -> S",(Y[s]@fit(Y,q)/y[s]-1).round(3), "Q const",fit(Y,q).round(3))
m,a=M["17","1.0"]; b=fit(np.c_[S-A0,A0],al); print("1.7B law B trained",(b@[m.sum()+a.sum()-a[0],a[0]]).round(3))
# law B on measured zero-step 1.0 points and SEQ
for n,(u,v) in {"Z0":(1.105,1.432),"SEQ*":(1.214,1.669)}.items():
    Y=np.c_[S-A0,A0][[2,6]]; c=np.linalg.solve(Y,[u,v]); print(n,"law B const",c.round(3),"other rates",{k:round(float(c@[S[i]-A0[i],A0[i]]),3) for i,k in enumerate(K)},"1.7B",(c@[m.sum()+a.sum()-a[0],a[0]]).round(3))
