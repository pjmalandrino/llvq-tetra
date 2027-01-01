"""Exploratory S3.x allocation with robust relative regret. No R, no validation, no model loading.
Input is the public docs/mesures/sub1bit-2026-12-25 folder. Output dir must not yet exist.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from allocate import read, table, optimize, bits, predict
import hashlib,sys,json
def scenarios(root,rep_file=None):
    sub=root/'autoquant/sub1'; cfg,k,l,b=read(sub)
    prices=predict(k.mean(2),l.mean(1))
    base={n:prices[n] for n in ('S1','S3')}
    m2=root/'theory10/derive2/M2'
    # Load ONLY the named REP_LR_V array, not the targets stored in the same archive.
    if rep_file is None:
        rep=[]
        for f in ('lr_16_4.npz','lr2.npz'):
            with np.load(m2/f,allow_pickle=False) as t:rep.append(t['REP_LR_V'].reshape(84,4))
        rep=np.column_stack(rep)
    else:
        rep=np.load(rep_file,allow_pickle=False)
        if rep.shape!=(28,3,8):raise ValueError("expected REP only array shaped 28x3x8")
        rep=rep.reshape(84,8)
    if not np.all(np.isfinite(rep)):raise ValueError("nonfinite REP")
    base['REP']=predict(k.mean(2),rep.mean(1))['S3']
    return cfg,b,base
def normalize(P,b,cap,h):
    G={};opt={};den={}
    for n,p in P.items():
        opt[n]=optimize(p,b,cap,h)
        g=p[np.arange(len(b)),h][:,None]-p
        den[n]=float(g[np.arange(len(b)),opt[n]].sum())
        if den[n]<1e-10:raise ValueError(n+' has no useful gain over HAND')
        G[n]=g/den[n]
    return G,opt,den
def fractions(G,x):return {n:float(a[np.arange(len(x)),x].sum()) for n,a in G.items()}
def robust(P,b,cap,h):
    G,opts,den=normalize(P,b,cap,h)
    i,j=np.where(b>=0)
    n=len(i)
    groups=(np.arange(len(b))[:,None]==i[None,:]).astype(float)
    cols=np.column_stack((groups,np.zeros(len(b))))
    row=np.r_[b[i,j],0.]
    payoff=np.vstack([np.r_[g[i,j],-1.] for g in G.values()])
    # Maximize the weakest fraction of the score improvement over HAND.
    c=np.r_[np.zeros(n),-1.]
    result=milp(c,integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.ones(n+1)),
         constraints=[LinearConstraint(cols,1.,1.),LinearConstraint(row,-np.inf,cap),LinearConstraint(payoff,0.,np.inf)],
         options={'mip_rel_gap':1e-7,'time_limit':90.})
    if not result.success:raise RuntimeError(result.message)
    mask=result.x[:-1]>.5
    assert np.array_equal(i[mask],np.arange(len(b)))
    x=j[mask];assert b[i[mask],x].sum()<=cap and abs(-result.fun-min(fractions(G,x).values()))<2.e-7
    return x,G,opts,{'min':-result.fun,'bound':-result.mip_dual_bound,'gap':result.mip_gap,'gains_at_optimum':den}
def write(root,out,rep_file=None):
    cfg,b,P=scenarios(root,rep_file)
    x,G,opts,diag=robust(P,b,cfg['cap_bits']-cfg['fixed_bits'],np.ones(84,int))
    print(diag)
    out.mkdir(parents=True,exist_ok=False)
    for name,y in {**opts,'ROBUST':x}.items():
        print(name,bits(y,cfg,b),sum(y!=opts['S3']),fractions(G,y))
        if name in ('ROBUST','REP'):
            f=out/f'S3_{name}.json'
            f.write_text(json.dumps(table(y,cfg),indent=0))
            print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    print('QK/VO/MLP\n',x.reshape(28,3).T)
    return x
if __name__=='__main__':write(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
