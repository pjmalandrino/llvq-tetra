"""Recompute row accounting independently. Cross-check selectors against brute force and simple DP."""
from robust import *
from recount import fetch,array
import itertools
from time import perf_counter
def bill(rows):
    assert len(rows)==28
    w=lambda n:48*((n+23)//24)
    def product(rows,r):return r*w(1024)+rows*w(r)+16*(r+rows)+64
    total=0
    for i,a in enumerate(rows):
        assert set(a)==set('qkcn') and all(type(y) is int for y in a.values())
        q,k,c,n=(a[t] for t in 'qkcn')
        assert all(0<y<1024 and y%24==0 for y in (q,k))
        assert 0<c<=1024 and c%12==0 and 0<n<=3072
        total+=product(2048,q)+product(1024,k)
        total+=c*w(1024)+16*c+32+(1024 if c<1024 else 0)
        total+=1024*w(2*c)+16*(1024+2*c)+32
        total+=2*(n*w(1024)+16*n+32)+1024*w(n)+16*1024+32+(12*n if n<3072 else 0)
        total+=16*((1024+c)*(i>=3)+1024*(i==27))
    return total
def simple(p,b,cap):
    # All available capacities, no pruning, first check integral conversion
    z=np.where(b<0,10**11,b).min(1)
    delta=b-z[:,None]
    u=int(np.gcd.reduce(delta[b>=0]))
    C=(cap-z.sum())//u
    v=np.zeros(C+1)
    for i in range(len(p)):
        new=np.full(C+1,np.inf)
        for j in np.flatnonzero(b[i]>=0):
            step=delta[i,j]//u
            if step<=C: np.minimum(new[step:],v[:C-step+1]+p[i,j],out=new[step:])
        v=new
    return v[-1]
def run(root):
    sub=root/'autoquant/sub1'; here=Path(__file__).parent
    o,a,t,z,R,L=fetch(sub);cfg,b,P=scenarios(root)
    cap=cfg['cap_bits']-cfg['fixed_bits']; h=t['HAND']
    tic=perf_counter()
    x,G,opt,info=robust(P,b,cap,h)
    print('seconds solver only',round(perf_counter()-tic,4))
    for k in P:
        p=P[k]; score=p[np.arange(84),opt[k]].sum()
        assert abs(score-simple(p,b,cap))<1e-10
        print('independent DP ok',k,score)
    assert np.array_equal(x,array(here/'candidates/S3_ROBUST.json',cfg))
    for k in ('S1','S3'):
        assert json.dumps(table(opt[k],cfg),indent=0).encode()==(sub/f'prices/alloc_{k}.json').read_bytes()
    for path in sorted(list((here/'candidates').glob('*.json'))+list((here/'proposals').glob('*.json'))):
        t[path.stem]=array(path,o)
    for n,y in t.items():
        total=bill(table(y,o))
        assert total==bits(y,o,b)<=427198208
        print(n,total,'unused bytes',(427198208-total)//8,'bits/matrix weight',round(total/440401920,8))
    print('FROZEN v ORIG, changed',sum(t['FROZENvo']!=t['ORIGvo']))
    for k in ('S3','S2','HAND','S3_REP'):
        print(k,'to ROBUST',np.sum((x!=t[k]).reshape(28,3),0))
    print('target MLP levels, price neutral permutations')
    for u,v in [(1128,1848),(1128,1800),(1080,1848)]:
        rows=table(h,cfg);rows[0]['n']=u;rows[27]['n']=v
        print(u,v,bill(rows)-cfg['cap_bits'])
    minimal=min((neg+up+big,neg,up,big) for neg,up,big in itertools.product(range(29),repeat=3)
                if neg>0 and 336*neg==384*up+816*big)
    print('fewest MLP moves exactly neutral starting at HAND',minimal)
    for k in ('S3','S2'):
        limit=bill(table(t[k],o))-cfg['fixed_bits']
        # HAND remains the fixed normalization point, even when excluded by the tighter cap.
        a,_,_,inf=robust(P,b,limit,h)
        print('tight cap',k,limit+cfg['fixed_bits'],'spent',bill(table(a,o)),'moves from ROBUST',sum(a!=x),'fractions with original denominators',fractions(G,a))
    gen=np.random.default_rng(42)
    valid=void=0
    for it in range(150):
        n=6
        bb=np.sort(gen.integers(10,110,(n,3)),axis=1)
        if it%3==0:bb[2,2]=-1
        hh=np.ones(n,int); lim=bb[:,1].sum()
        prices={str(a):-np.sort(gen.random((n,3)),axis=1) for a in range(3)}
        menu=np.array(list(itertools.product(range(3),repeat=n)))
        use=bb[np.arange(n),menu]
        menu=menu[(use.sum(1)<=lim)&(use.min(1)>0)]
        p=prices['0']; y=optimize(p,bb,lim,hh)
        assert abs(p[np.arange(n),y].sum()-p[np.arange(n),menu].sum(1).min())<1.e-10
        if valid<20:
            g=np.array([p[:,1].sum()-p[np.arange(n),menu].sum(1) for p in prices.values()])
            if np.min(g.max(1))<=1.e-10:
                try: robust(prices,bb,lim,hh)
                except ValueError: void+=1; continue
                raise AssertionError("Zero denominator should fail")
            valid+=1
            target=(g/g.max(1)[:,None]).min(0).max()
            y,_,_,inf=robust(prices,bb,lim,hh)
            assert abs(inf['min']-target)<1.e-6
    assert np.array_equal(h,optimize(np.ones(b.shape),b,cap,h))
    assert valid==20
    print('Zero-gain scenarios explicitly rejected',void)
    print('PASS 150 single scenario, 20 robust vs exhaustive, all prices equal -> HAND')
if __name__=='__main__':run(Path(sys.argv[1]))
