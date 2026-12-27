"""Pleias-350m under plain rounding, an arm nobody had run. Block 0's attention original, 4 held-out train windows, positions 1::4. usage: prtn.py single|joint rtn4 [rtn3]"""
from bench import *
MODELS["p"]=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6")
X=train("p",32,36); n=Net("p",X); N=n.N; say("net")
for arm in sys.argv[2:]:
    fn=HERE/f"prtn_{arm}.npz"; W={k:{t:rtn(n.mod(k,t).weight.data,2**int(arm[3:])) for t in (ATT if k%2==0 else ("gate","up","down"))} for k in range(1,N)}; O={k:{t:n.mod(k,t).weight.data for t in W[k]} for k in W}
    def cg(k,h):
        for t,x in W[k].items(): n.mod(k,t).weight.data=x
        y=n.g(k,h)
        for t,x in O[k].items(): n.mod(k,t).weight.data=x
        return y
    if sys.argv[1]=="single":
        s=np.zeros(N); f=np.zeros((N,2))
        for k in range(1,N):
            h=n.H[k]; g=n.H[k+1]-h; e=cg(k,h)-g; q=h.norm(dim=-1,keepdim=True); u,v=(g/q)[:,1:],(e/q)[:,1:]; g2=float(u.square().sum()); f[k]=[-float((u*v).sum())/g2,float(v.square().sum())/g2]; s[k]=n.tail(k,e).mean()
        np.savez(fn,s=s,f=f); d=f[:,1]-f[:,0]; say("SINGLE",arm,"S'",round(s.sum(),4),"attention",round(s[2::2].sum(),4),"| delta medians attention",round(np.median(d[2::2]),3),"MLP",round(np.median(d[1::2]),3))
    else:
        z=dict(np.load(fn)); h=n.H[0]
        for k in range(N): h=h+(n.g(k,h) if k==0 else cg(k,h)); h[:,0]=n.H[k+1][:,0]
        j=n.klw(h); np.savez(fn,**z,joint=j); say("JOINT",arm,round(j.mean(),4),"by window",np.round(j,3).tolist(),"S'",round(z["s"].sum(),4),"factor",round(j.mean()/z["s"].sum(),3))
