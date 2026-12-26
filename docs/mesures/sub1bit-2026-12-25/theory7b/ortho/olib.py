import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory7b/resp")
from blib import *
OO=R/"theory7b"/"ortho"; TS=("up","gate","down")
class Arms(Bench):
    def __init__(s,w):
        super().__init__(w); s.ML=list(range(1,s.N,2)); s.AT=list(range(2,s.N,2)); r=np.load(O/f"s1_{w}.npz"); s.at=r["at"]; s.tg=r["K_neurons"]; s.load(s.AT,"x")
        cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); X=torch.stack([torch.from_numpy(x[:T].copy()) for x in cal[np.random.default_rng(11).permutation(len(cal))[:8]]]).to(DEV).long(); h=s.org.embed_tokens(X); s.U=[];s.Y=[]; s.W=[]
        for l in range(s.n):
            h=h+s.raw(s.org,2*l,h); u=s.org.layers[l].post_attention_layernorm(h); y=s.org.layers[l].mlp(u); h=h+y; s.U.append(u.half()); s.Y.append(y.half()); s.W.append(h.norm(dim=-1,keepdim=True).reciprocal().half() if 0 else h.norm(dim=-1,keepdim=True).reciprocal())
    def weights(s,kind):
        """list of dicts up, gate, down of a base kind"""
        s.load(s.ML,kind); return [{t:s.m.layers[l].get_submodule(ch.PATHS[t]).weight.data.clone() for t in TS} for l in range(s.n)]
    def put(s,A):
        for l,x in enumerate(A):
            for t in TS: s.m.layers[l].get_submodule(ch.PATHS[t]).weight.data=x[t]
            s.e[2*l+1]=s.raw(s.m,2*l+1,s.H[2*l+1])-s.raw(s.org,2*l+1,s.H[2*l+1])
    def scale(s,A,mode):
        """down times beta with <f - beta f^, beta f^> = 0 on the train windows, one a group or one a row"""
        o=[]; B=[]
        for l,x in enumerate(A):
            m=s.org.layers[l].mlp; u=s.U[l].float(); z=m.act_fn(u@x["gate"].T)*(u@x["up"].T); fh=((z@x["down"].T)*s.W[l])[:,1:]; f=(s.Y[l].float()*s.W[l])[:,1:]; d=(0,1) if mode=="row" else (0,1,2)
            b=(f*fh).sum(d)/fh.square().sum(d).clamp_min(1e-20); b=torch.where(torch.isfinite(b),b,torch.ones_like(b)); o.append({**x,"down":x["down"]*(b[:,None] if mode=="row" else b)}); B.append(float(b.float().mean()))
        return o,B
    def stats(s,a):
        c=[]
        for k in s.ML: g=s.raw(s.org,k,s.H[k]); y=s.H[k+1].norm(dim=-1,keepdim=True); ee=float(a[k])*s.e[k]; gh=((g+ee)/y)[:,1:]; ee=(ee/y)[:,1:]; g=(g/y)[:,1:]; q=lambda u,v:float((u*v).sum()); c.append([q(ee,gh)/(q(ee,ee)*q(gh,gh))**.5,q(ee,ee)/q(g,g),q(gh,gh)/q(g,g)])
        return np.array(c)
    def run(s,name,A,a0=None,match=True,extra=""):
        s.put(A); a=np.ones(s.N); K=np.zeros(s.N); c0=s.stats(a)
        for k in s.ML:
            if match: a[k],K[k]=solve(lambda x:s.single(k,x),s.tg[k],1. if a0 is None else a0[k])
            else: K[k]=s.single(k,1.)
        s.amp=a.copy(); j=s.joint(set(s.AT+s.ML)); S=s.at[1:].sum()+K.sum(); c=s.stats(a); w=K[s.ML]/K.sum(); r=dict(name=name,S=S,J=j,k=j/S,c1=float((c[:,0]*w).sum()),ac1=float((abs(c[:,0])*w).sum()),pre=float((c0[:,0]*w).sum()),e2=float((c[:,1]*w).sum()),rho=float((c[:,2]*w).sum()),amp=float(np.median(a[s.ML])),bad=float(np.abs(K[s.ML]/s.tg[s.ML]-1).max()))
        say(f"{s.w} {name:14s} S' {S:.4f} joint {j:.4f} joint/S' {r['k']:.4f} | c1 {r['c1']:+.3f} mean|c1| {r['ac1']:.3f} (before match {r['pre']:+.3f}) |e|2/|f|2 {r['e2']:.3f} rho {r['rho']:.3f} | amp med {r['amp']:.2f} match err {r['bad']:.3f} {extra}"); s.res[name]=r
        import json; json.dump(s.res,open(OO/f"res_{s.w}_{s.tag}.json","w"),indent=0); return a
    res={}; tag="x"
