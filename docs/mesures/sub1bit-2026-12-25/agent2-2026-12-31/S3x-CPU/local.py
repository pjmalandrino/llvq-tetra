"""Étude CPU 2. Les fonctions de score ne voient que des contextes locaux."""
from experiment import *
def local_prices(o):
    n=o.n
    def measure(h,out,raw=False):
        z=h[n:];v=o.st[out][0][n:]
        if raw:return np.mean((z-v)**2/(1e-5+(v*v).mean(axis=-1,keepdims=True)))
        return np.mean((norm(z)-norm(v))**2)
    def fitted(h,i,m,mode):
        u,w,lam=o.opts[i][m][:3]
        a=act(h,u)
        q=quant(ridge(a[:n],o.st[i+1][0][:n]-h[:n],w,lam),mode)
        return h+a@q,(u,q)
    def branch(h,params):
        u,q=params
        return act(h,u)@q
    scores={}
    def add(key,i,m,loss):
        scores.setdefault(key,np.full((L,3),np.nan))[i,m]=loss
    for i in range(L):
        for mode in ('float','round'):
            clean=o.st[i][0]
            prev=fitted(o.st[i-1][0],i-1,1,mode)[0] if i>0 else clean
            centers=[fitted(prev,i,m,mode)[0] for m in range(3)]
            if i+1<L:
                h0=centers[1]
                next0,fix=fitted(h0,i+1,1,mode)
            for m,cen in enumerate(centers):
                hc=fitted(clean,i,m,mode)[0]
                add('solo_'+mode,i,m,measure(hc,i+1))
                if i+1<L:
                    nxt=fitted(cen,i+1,1,mode)[0]
                    if m==1: np.testing.assert_allclose(nxt,next0,atol=1e-11)
                else:nxt=cen
                j=min(L,i+2)
                add('local_'+mode,i,m,measure(nxt,j))
                if mode=='float':
                    add('raw_solo',i,m,measure(hc,i+1,True))
                    add('no_next',i,m,measure(cen,i+1))
                    if i+1<L:
                        u1,w1=o.M[0][i+1],o.M[1][i+1]
                        kept=cen+branch(cen,fix)
                        skip=next0+(cen-h0)
                        orig=skip+(act(cen,u1)-act(h0,u1))@w1
                        npv=fitted(hc,i+1,1,mode)[0]
                        if m==1:
                            for test in (kept,skip,orig):
                                np.testing.assert_allclose(test,nxt,atol=1e-11)
                    else:kept=skip=orig=cen;npv=hc
                    add('no_previous',i,m,measure(npv,j))
                    add('next_fixed',i,m,measure(kept,j))
                    add('next_identity',i,m,measure(skip,j))
                    add('next_original',i,m,measure(orig,j))
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores

def worker2(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    cal,price,test=[rng.normal(size=(size,D)) for size in (128,128,384)]
    obj=Bench(net,cal,price,'round')
    scores=local_prices(obj)
    s1=obj.isolated()
    ref=obj.construct(HAND)
    _,s2,s4=obj.baselines(ref,price)
    def medfloor(v):
        if np.median(v)>0: return floor(v)
        print('nonpositive median at seed',seed,'values',v,flush=True)
        return np.where(v>0,v,.01*np.median(v[v>0]) if np.any(v>0) else 0.)
    scores.update(S1=s1,S2=s1*(medfloor(s2)/s1[:,1])[:,None],S4=s1*(medfloor(s4)/s1[:,1])[:,None])
    scores["S4_raw"]=s1*(s4/s1[:,1])[:,None]
    qtest=lp(fw(test,net))
    lh=obj.eval(ref,test,qtest)
    res=[]
    for i,j in pairs:
        val=obj.eval(obj.construct(move(i,j)),test,qtest)
        res.append(dict(seed=seed,up=i,down=j,reference=lh,actual=val-lh,
                      **{k:s[i,2]-s[i,1]+s[j,0]-s[j,1] for k,s in scores.items()}))
    return res
if __name__=='__main__':
    lo,hi=(map(int,sys.argv[1:3]) if len(sys.argv)>2 else (82000,82024))
    root=pathlib.Path(sys.argv[3] if len(sys.argv)>3 else 'run2')
    root.mkdir(exist_ok=True)
    with mp.Pool(5) as pool, (root/'swaps.csv').open('w') as f:
        for i,items in enumerate(pool.imap(worker2,range(lo,hi))):
            if not i:
                a=csv.DictWriter(f,fieldnames=list(items[0]));a.writeheader()
            a.writerows(items);f.flush()
            print(lo+i,flush=True)
