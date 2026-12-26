import sys,io,contextlib,numpy as np; sys.path.insert(0,"theory2")
with contextlib.redirect_stdout(io.StringIO()): exec(open("theory2/laws.py").read())
rng=np.random.default_rng(0)
def fit(i,X): return np.linalg.lstsq(X[i]*W[i,None],y[i]*W[i],rcond=None)[0]
q=[0,1,2,3] if K[0][0]=="q" else None; s=[4,5,6,7]
print(K); print("attn share",(X[:,1]/X.sum(1)).round(3))
for nm,f in (("map S as read",(1,1)),("rescaled to the run rates .975/.937",(.975,.937))):
    Z=X*np.array([f[0]]*4+[f[1]]*4)[:,None]; b=fit(list(range(8)),Z); bq=fit(q,Z); print(nm,"both",b.round(3),(Z@b/y-1).round(3),"| Q only",bq.round(3),"-> S",(Z[s]@bq/y[s]-1).round(3))
    B=np.array([np.linalg.lstsq(Z[q]*W[q,None]*1,(y[q]*(1+rng.normal(0,.02,4)))*W[q],rcond=None)[0] for _ in range(4000)]); P=B@Z[s].T/y[s]-1; print("  Q-only with 2% noise on each point: a,b sd",B.std(0).round(2),"S pred error sd",P.std(0).round(2))
    b1=np.array([(y[q]/ (Z[q].sum(1))).mean()]); print("  one constant from Q on S",(b1*Z[s].sum(1)/y[s]-1).round(3))
    # physically pinned a=1
    be=((y[q]-Z[q,0])@(Z[q,1]))/(Z[q,1]@Z[q,1]); print("  a=1 pinned, b from Q",be.round(3),"-> S",((Z[s,0]+be*Z[s,1])/y[s]-1).round(3))
