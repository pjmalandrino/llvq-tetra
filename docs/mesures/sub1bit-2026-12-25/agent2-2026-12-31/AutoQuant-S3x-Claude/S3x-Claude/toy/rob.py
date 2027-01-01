"""Private, synthetic sanity check of the maximin criterion. No Qwen data."""
from bench import *
def repair(o):
    U,W,B=o.M
    n=o.n
    d=np.zeros_like(o.x[:n])
    for i in range(L):
        h,a=o.st[i]; h=h[:n]; f=a[:n]@W[i]
        df=act(h+d,U[i])@W[i]-f
        u,w,lam,A,c,K,ref,q,e,t=o.opts[i][1]
        m=f.T@f
        def drift(ee):
            op=np.linalg.solve(m+.01*np.trace(m)/D*np.eye(D),f.T@ee[:n])
            return d+df+ee[:n]+df@op
        scale=1/np.linalg.norm(h+f,axis=1,keepdims=True)
        z=A[:n]*scale
        q2=q-np.linalg.solve(z.T@z+.01*np.sum(z*z)/len(q)*np.eye(len(q)),z.T@(drift(e)*scale))
        e2=A@q2-(o.st[i+1][0]-o.st[i][0])
        o.opts[i][1]=(u,w,lam,A,c,K,ref,q2,e2,t)
        d=drift(e2)
def run2(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    cal,x,ev=[rng.normal(size=(size,D)) for size in (128,128,384)]
    o=Bench(net,cal,x,'round')
    s=o.isolated()
    r=s/s[:,1:2]
    def prices(v):
        assert np.median(v)>0
        return r*np.maximum(v,.01*np.median(v))[:,None]
    p={'S1':s,'S3':prices(roll(o,x)(slope=True)[1])}
    old=[row[1] for row in o.opts]
    repair(o)
    p['REP']=prices(roll(o,x)(slope=True)[1])
    for i,row in enumerate(old):o.opts[i][1]=row
    choices={k:choose(q) for k,q in p.items()}
    normg=[]
    for q in p.values():
        g=q[:,1].sum()-q[np.arange(L),menu].sum(1)
        assert np.max(g)>1e-10
        normg.append(g/np.max(g))
    choices['ROBUST']=menu[np.argmax(np.min(normg,axis=0))]
    choices['DUO']=menu[np.argmax(np.min(normg[1:],axis=0))]
    # S2 is used only after deciding
    choices['S2']=choose(prices(o.eval(o.construct(HAND),x,lp(fw(x,net)),True)[1]))
    choices['HAND']=HAND.copy()
    true=lp(fw(ev,net))
    out=[]
    for n,xv in choices.items():
        mods=o.construct(xv); h=ev
        for u,w in mods:h=h+act(h,u)@w
        z=norm(h)@net[2]
        out.append(dict(seed=seed,name=n,alloc=''.join(map(str,xv)),kl=kl(true,z),agreement=agr(true,z)))
    return out
if __name__=='__main__':
    dest=pathlib.Path(sys.argv[1])
    with mp.Pool(6) as pool, dest.open('x') as out:
        for i,rs in enumerate(pool.imap(run2,range(85000,85048))):
            if not i:
                a=csv.DictWriter(out,fieldnames=list(rs[0]));a.writeheader()
            a.writerows(rs);out.flush()
            print(rs[0]['seed'],flush=True)
