"""Allocator for Qwen3 0.6B paper menu. Reads ONLY prices/s1.npz, prices/L.npz and design/options.json. CPU NumPy.
Usage python allocate.py /path/to/autoquant/sub1 /new/output/directory
"""
import numpy as np,json,hashlib,sys
from pathlib import Path
from itertools import product
def optimize(score,size,capacity,home):
    """Multiple-choice knapsack, exact DP on reachable costs with Lagrangian pruning. Price tie -> fewest level steps."""
    good=size>=0
    assert np.isfinite(score[good]).all() and (size[good]>0).all() and (size*good).min()>=0
    n,m=score.shape
    p=np.where(good,score,np.inf)
    idx=np.arange(n)
    b=np.where(good,size,0).astype(np.int64)
    def pick(lam):
        z=p+lam*b
        y=z.argmin(1)
        return b[idx,y].sum(),y
    assert np.where(good,b,np.inf).min(1).sum()<=capacity
    lo,hi=0.,max(np.ptp(p[good]),1.)
    assert pick(hi)[0]<=capacity
    if pick(0.)[0]<=capacity:hi=0.
    else:
        for i in range(60):
            mid=(lo+hi)/2
            if pick(mid)[0]<=capacity:hi=mid
            else:lo=mid
    _,ub=pick(hi)
    dual=p+hi*b
    penalty=dual-dual.min(1,keepdims=True)
    gap=p[idx,ub].sum()-(dual.min(1).sum()-hi*capacity)
    tol=1e-11*(1+np.abs(p[good]).max()*n)
    assert gap>=-tol
    # Any optimal allocation has sum of nonnegative penalties <= gap.
    # States store (price, distance, path, penalty). For each exact weight keep the best.
    # Discard expensive levels first. Start narrow, grow if needed, certify by the dual bound.
    limit=min(gap+tol,max(tol,(np.max(p[good])-np.min(p[good]))*0.0005))
    order=np.argsort(np.sum(penalty<=gap+tol,axis=1),kind="stable")
    while True:
        states={0:(0.,0,(),0.)}
        for i in order:
            tmp={}
            for j in np.flatnonzero(penalty[i]<=limit):
                step=int(b[i,j]);delta=float(penalty[i,j]);cost=float(p[i,j]);dist=abs(int(j-home[i]))
                for k,(v,d,h,w) in states.items():
                    if w+delta>limit or k+step>capacity:continue
                    cand=(v+cost,d+dist,h+(int(j),),w+delta)
                    if k+step not in tmp or cand[:2]<tmp[k+step][:2]:tmp[k+step]=cand
            # A state which is cheaper in both resources always dominates.
            if len(tmp)>50:
                states={}; bestkey=(np.inf,0)
                for k in sorted(tmp):
                    key=tmp[k][:2]
                    if key<bestkey:states[k]=tmp[k];bestkey=key
            else: states=tmp
        if states:
            best=min(states.values())
            if best[0]-(dual.min(1).sum()-hi*capacity)<=limit+tol or limit>=gap+tol:break
        assert limit<gap+tol
        limit=min(gap+tol,limit*3)
    return np.array(best[2])[np.argsort(order)]
def read(root):
    cfg=json.loads((root/'design/options.json').read_text())
    a=np.load(root/'prices/s1.npz',allow_pickle=False)
    direct=a['kl']
    l=np.load(root/'prices/L.npz',allow_pickle=False)['L'].reshape(84,-1)
    assert np.all(a['hand']==1) and direct.shape==(84,4,16) and l.shape==(84,16)
    labels=('qk','vo','mlp')
    bits=np.full((84,4),-1,dtype=int)
    for i in range(84):
        for j,c in enumerate(cfg['levels'][labels[i%3]]):
            bits[i,j]=c['bits_blocks_0_2' if i//3<3 else 'bits_blocks_3_27']
            assert c['hand']==(j==1)
    assert np.array_equal(bits,a['size']) and cfg['fixed_bits']+bits[:,1].sum()==cfg['cap_bits']==427198208
    assert np.all(np.isfinite(l)) and np.all(direct[bits>=0]>0)
    return cfg,direct,l,bits
def predict(s,l):
    h=s[:,1]; ratios=s/h[:,None]
    assert np.median(l)>0
    w=np.maximum(l,.01*np.median(l))
    geo=np.sqrt(w*h)
    v=geo.reshape(28,3);vg=(v*w.reshape(28,3).sum(0)/v.sum(0)).ravel()
    y=np.sqrt(ratios)-1
    return {'S3':ratios*w[:,None],'S1':s,'geom':ratios*geo[:,None],
           'avg':ratios*(h/h.sum()+w/w.sum())[:,None],
           'typegeom':ratios*vg[:,None],
           'sec':y*w[:,None]+y*y*h[:,None]}
def table(y,cfg):
    labels=('qk','vo','mlp')
    def get(i):return cfg['levels'][labels[i%3]][y[i]]['level']
    return [dict(q=get(i)[0],k=get(i)[1],c=get(i+1),n=get(i+2)) for i in range(0,len(y),3)]
def bits(y,cfg,b):
    v=b[np.arange(len(y)),y]
    assert np.all(v>0)
    total=cfg['fixed_bits']+int(v.sum())
    assert total<=cfg['cap_bits']
    return total
def generate(root,out):
    cfg,s,l,b=read(root)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    P=predict(s.mean(-1),l.mean(-1))
    X={n:optimize(p,b,cfg['cap_bits']-cfg['fixed_bits'],np.ones(84,int)) for n,p in P.items()}
    y=X['S3'].copy();y[2],y[-1]=y[-1],y[2]
    assert bits(y,cfg,b)==bits(X['S3'],cfg,b)
    for n,z in [('S3',X['S3']),('S1',X['S1']),('S3_swap',y),('S3_geom',X['geom'])]:
        print(n,bits(z,cfg,b),'bits',sum(z!=X['S3']),'changes vs S3')
        (out/(n+'.json')).write_text(json.dumps(table(z,cfg),indent=0))
    for f in sorted(out.glob('*.json')):print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]))
