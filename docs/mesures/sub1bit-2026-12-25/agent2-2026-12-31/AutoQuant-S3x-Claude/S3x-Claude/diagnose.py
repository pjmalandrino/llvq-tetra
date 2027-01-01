"""Diagnostics *only*, including assembled-reference measurements; never used by allocate.py."""
from allocate import *
from recount import price,fetch,ci,totals,load
from itertools import combinations
def gains(p,x,y):
    return float((totals(p,x)-totals(p,y)).sum())
def swap(x,i,j):
    y=x.copy(); y[i],y[j]=x[j],x[i];return y
def swaps(x,p,bits):
    return sorted(((gains(p,x,swap(x,i,j)),i//3,j//3) for i,j in combinations(range(2,84,3),2) if x[i]!=x[j]),reverse=True)
def main(root,N):
    cfg,a,t,z,r,l=fetch(root); b=a['size']; s=a['kl']
    m2=root.parents[1]/'theory10/derive2/M2'
    cur=load(m2/'ident_0_4.npz');O=cur['O'];R=cur['R']
    print('M2, max closure',abs(O[...,0]-O[...,1]+O[...,2]).max(),'gradient rel error',np.linalg.norm(R-r[:,:4].reshape(28,3,4))/np.linalg.norm(R))
    print('M2, total fall, exact linear, exact curvature, R, GN/2')
    for sl in (slice(None),slice(0,4),slice(4,28),slice(27,28)):
        u=O[sl].mean(axis=-2).sum((0,1))
        print(sl,np.round([u[0],u[1],u[2],R[sl].mean(-1).sum(),u[5]],5))
    P=predict(s.mean(-1),l.mean(-1)); P['S2']=price(s.mean(-1),r.mean(-1))
    solve=lambda q:optimize(q,b,cfg['cap_bits']-cfg['fixed_bits'],t['HAND'])
    X={k:solve(p) for k,p in P.items()}
    for n in ('S1','S2','S3'):
        assert np.array_equal(X[n],t[n])
    x=t['S3'];y=swap(x,2,83);X['swap']=y
    print('MLP switches, top 3 by each score, rank and predicted gain of 0-27 among heterogeneous MLP pairs')
    for k in ('S1','S2','S3','geom'):
        a1=swaps(x,P[k],b)
        print(k,len(a1),str(a1[:3]),[(j+1,round(v,5)) for j,(v,i,t1) in enumerate(a1) if i==0 and t1==27])
    print("candidate/bits/changed vs S3,27 MLP level; predicted gain over S3 at S1,S2,S3; share of price gap under S2")
    for n,v in X.items():
        print(n,bits(v,cfg,b),sum(x!=v),table(v,cfg)[27]['n'],np.round([gains(P[a],x,v) for a in ('S1','S2','S3')],6),round(gains(P['S2'],x,v)/gains(P['S2'],x,X['S2']),4))
    z4,z8=[load(m2/k) for k in ('lr_16_4.npz','lr2.npz')]
    for j,d in enumerate([z4,z8]):
        sl=s[...,4*j:4*(j+1)].mean(-1)
        for k in ['ISO_LR','ISO_REAL','HAND_LR','HAND_REAL','REP_LR']:
            if k+'_V' in d: w=d[k+'_V'].reshape(84,-1)
            elif k=='HAND_REAL':w=r[:,4:8]
            else: continue
            print('M2',j,k,'MLP 0/27',np.round(w[[2,83]].mean(-1),6),'swap gain',round(gains(price(sl,w.mean(-1)),x,y),6))
    # Independent validation of table directions at fixed choices on resampled price windows
    g=np.random.default_rng(20261231)
    B=[]; st=[];ris=[]; tr=[]
    for j in range(N):
        idx=g.integers(0,16,16)
        k=s[:,:,idx].mean(-1); u=r[:,idx].mean(-1); w=l[:,idx].mean(-1)
        q=predict(k,w); q['S2']=price(k,u)
        B.append([gains(p,x,y) for p in (q['S1'],q['S2'],q['S3'])])
        sw=swaps(x,q['S1'],b)[0][1:]
        tr.append(sw)
        if j<200:
            results={n:solve(q[n]) for n in ('S3','geom','S2')}
            st.append([[sum(h!=X[n]),h[2],h[83]] for n,h in results.items()])
            ris.append([gains(q['S2'],x,h) for h in (X['geom'],y)])
    print('fixed S3 and swapped, quantiles 2.5/50/97.5% for prices S1,S2,S3',N,'resamples')
    print(np.round(np.quantile(B,[.025,.5,.975],axis=0),6))
    from collections import Counter
    print('most frequent preferred switches by S1 on fixed S3',Counter(tr).most_common(6))
    for j,k in enumerate(('S3','geom','S2')):
        h=np.array(st)[:,j]
        print(k,len(st),'re-solves, number changed quantiles',np.quantile(h[:,0],[.025,.5,.975]),'i=0,27 indices 0 to 3',np.bincount(h[:,1],minlength=4),np.bincount(h[:,2],minlength=4))
    print('gain under resampled S2 of fixed geom,swap',np.round(np.quantile(ris,[.025,.5,.975],axis=0),6))
    for k in ('S2','S3'):
        print(k,'VO term alone, 28 blocks, ranking not the KL')
        ii=np.arange(1,84,3)
        v=optimize(P[k][ii],b[ii],b[ii,1].sum(),t['HAND'][ii])
        zz=t['HAND'].copy();zz[ii]=v
        print(v, 'delta blocks vs S2vo and PAIRvo',sum(zz!=t['S2vo']),sum(zz!=t['PAIRvo']),'S2 proxy vs HAND',gains(P['S2'],t['HAND'],zz))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 2000)
