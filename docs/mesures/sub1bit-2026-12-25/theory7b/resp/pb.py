"""The probes. No joint of the full assembly here. usage: pb.py q|p"""
from blib import *
w=sys.argv[1]; b=Bench(w); N=b.N; ML=list(range(1,N,2)); AT=list(range(2,N,2)); ALL=AT+ML; r=dict(np.load(O/f"s1_{w}.npz")); b.load(AT,"x"); gen=torch.Generator().manual_seed(5); out={}
rel=lambda x,k:float((x.square().sum(-1)/b.H[k+1].square().sum(-1))[:,1:].mean()); dot=lambda x,y,k:float(((x*y).sum(-1)/b.H[k+1].square().sum(-1))[:,1:].mean())
def local(k,d):
    """inherited error d at the input of k: carried by the original group (V), by the compressed one (U), and the fresh source f"""
    h=b.H[k]+d; V=d+b.raw(b.org,k,h)-b.raw(b.org,k,b.H[k]); a=float(b.amp[k]); U=V+a*((b.raw(b.m,k,h)-b.raw(b.org,k,h))-b.e[k]); f=a*b.e[k]
    return [rel(V,k),rel(U,k),rel(f,k),dot(V,f,k),dot(U,f,k)],V+f
say("start")
for kind in ("neurons","product","rdel","gaus","rdelr","gausr","mirror"):
    b.load(ML,kind); b.amp=r["a_"+kind].copy(); s=np.where(np.arange(N)%2==0,r["at"],r["K_"+kind]); s[0]=0
    ty=np.zeros((N,5)); rn=np.zeros((N,5)); d=torch.zeros_like(b.H[0])
    for k in range(N):
        if k==0: st=np.zeros((N,6)); d=torch.zeros_like(b.H[1]); continue
        z=torch.randn(d.shape,generator=gen).to(DEV); z=z*(b.H[k].norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True))*.1**.5; z[:,0]=0
        g0=b.raw(b.org,k,b.H[k]); ee=float(b.amp[k])*b.e[k]; gh=g0+ee; y=b.H[k+1].norm(dim=-1,keepdim=True); g0,ee,gh=[(v/y)[:,1:] for v in(g0,ee,gh)]; dt=lambda u,v:float((u*v).sum()); st[k]=[dt(ee,gh)/(dt(ee,ee)*dt(gh,gh))**.5,dt(ee,g0)/(dt(ee,ee)*dt(g0,g0))**.5,dt(gh,gh)/dt(g0,g0),dt(ee,ee)/dt(g0,g0),0,0]
        rJ=lambda M,a_:None; o1=b.raw(b.org,k,b.H[k]+z)-b.raw(b.org,k,b.H[k]); c1=o1+float(b.amp[k])*((b.raw(b.m,k,b.H[k]+z)-b.raw(b.org,k,b.H[k]+z))-b.e[k]); st[k,4]=rel(c1,k)/rel(o1,k); o1=b.raw(b.org,k,b.H[k]+d)-b.raw(b.org,k,b.H[k]); c1=o1+float(b.amp[k])*((b.raw(b.m,k,b.H[k]+d)-b.raw(b.org,k,b.H[k]+d))-b.e[k]); st[k,5]=rel(c1,k)/max(rel(o1,k),1e-12)
        rn[k],_=local(k,z); ty[k],d=local(k,d); d[:,0]=0
    K0=b.kl(b.H[N]+d); say(kind,"K0 (sources carried by the original) from the same pass",round(K0,4))
    q=[]
    for o in range(4):
        sel=[k for k in ALL if (k//2)%4==o]; j=b.joint(set(sel)); q.append([j,s[sel].sum()])
    q=np.array(q); out|={kind+"_st":st,kind+"_ty":ty,kind+"_rn":rn,kind+"_K0":K0,kind+"_q":q}; g=lambda x:np.log(np.maximum(x[2:,1],1e-12)/np.maximum(x[2:,0],1e-12)); say(kind,"MLP medians c1 c2 |fh|2/|f|2 |e|2/|f|2 Jgain random, typical",np.round(np.median(st[1::2],0),3).tolist(),"energy-weighted by single KL",np.round((st[1::2]*s[1::2,None]).sum(0)/s[1::2].sum(),3).tolist())
    say(kind,"S'",round(s.sum(),4),"K0/S",round(K0/s.sum(),3),"| sum log U/V random: attn",round(g(rn)[::2].sum(),3),"mlp",round(g(rn)[1::2].sum(),3),"typical: attn",round(g(ty)[::2].sum(),3),"mlp",round(g(ty)[1::2].sum(),3),"| quarter kappa",np.round(q[:,0]/q[:,1],3).tolist(),"pooled",round(q[:,0].sum()/q[:,1].sum(),4)); np.savez(O/f"pb_{w}.npz",**out)
