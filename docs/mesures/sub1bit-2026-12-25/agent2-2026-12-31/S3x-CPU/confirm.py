"""Troisième panel. Réplication du bras no_previous choisi sur le deuxième."""
from local import *
def controls(obj):
    out={k:np.empty((L,3)) for k in ('PAIR','frozen','original','identity')}
    n=obj.n
    def branch(h,params):
        u,w=params
        return act(h,u)@w
    def clean_fit(h,i,m):
        u,w,lam=obj.opts[i][m][:3]
        a=act(h,u)
        q=ridge(a[:n],obj.st[i+1][0][:n]-h[:n],w,lam)
        return h+a@q,(u,q)
    def metric(z,t):
        return np.mean((norm(z[n:])-norm(t[n:]))**2)
    for i in range(L):
        h=obj.st[i][0]
        all_c=[clean_fit(h,i,m)[0] for m in range(3)]
        target=obj.st[min(i+2,L)][0]
        if i+1==L:
            for k in out:
                out[k][i]=[metric(a,target) for a in all_c]
            continue
        base=all_c[1]
        y0,fix=clean_fit(base,i+1,1)
        orig=obj.M[0][i+1],obj.M[1][i+1]
        for m,a in enumerate(all_c):
            same=y0+(a-base)
            changed=clean_fit(a,i+1,1)[0]
            vals=dict(PAIR=changed,identity=same,frozen=a+branch(a,fix),
                      original=same+(branch(a,orig)-branch(base,orig)))
            for k,z in vals.items():
                if m==1:np.testing.assert_allclose(z,y0,atol=1.e-11)
                out[k][i,m]=metric(z,target)
    return out

def worker3(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    cal,price,test=[rng.normal(size=(size,D)) for size in (128,128,384)]
    obj=Bench(net,cal,price,'round')
    scores=controls(obj)
    local=local_prices(obj)
    np.testing.assert_allclose(scores['PAIR'],local['no_previous'],atol=1.e-12)
    for k in ['solo_float','solo_round','local_float']:
        scores[k]=local[k]
    s1=obj.isolated()
    ref=obj.construct(HAND)
    _,s2,s4=obj.baselines(ref,price)
    def safe(v):
        if np.median(v)>0: return floor(v)
        print('nonpositive median at seed',seed,'values',v,flush=True)
        return np.where(v>0,v,.01*np.median(v[v>0]) if np.any(v>0) else 0.)
    scores.update(S1=s1,S2=s1*(safe(s2)/s1[:,1])[:,None],S4=s1*(safe(s4)/s1[:,1])[:,None])
    scores['S4_raw']=s1*(s4/s1[:,1])[:,None]
    p=lp(fw(test,net))
    lh=obj.eval(ref,test,p)
    rows=[]
    for i,j in pairs:
        val=obj.eval(obj.construct(move(i,j)),test,p)
        rows.append(dict(seed=seed,up=i,down=j,reference=lh,actual=val-lh,
                      **{k:s[i,2]-s[i,1]+s[j,0]-s[j,1] for k,s in scores.items()}))
    return rows
if __name__=='__main__':
    lo,hi=(map(int,sys.argv[1:3]) if len(sys.argv)>2 else (83000,83048))
    root=pathlib.Path(sys.argv[3] if len(sys.argv)>3 else 'run3')
    root.mkdir(exist_ok=True)
    with mp.Pool(6) as pool, (root/'swaps.csv').open('w') as f:
        for i,items in enumerate(pool.imap(worker3,range(lo,hi))):
            if not i:
                a=csv.DictWriter(f,fieldnames=list(items[0]));a.writeheader()
            a.writerows(items);f.flush()
            print(lo+i,flush=True)
