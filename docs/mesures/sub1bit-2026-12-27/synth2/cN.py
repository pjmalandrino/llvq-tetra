"""c_N, the pre-norm reading: no coder in it. c_N = mean over positions of <x, x'>/|x|^2, x the input of the matrix on the original stream, x' on the displaced one.
n1 = the pre-norm output (gate, up; q, k, v). n2 = the input of down (activations) or of o (attention mix). n12 = mean of the two.
Compared with the measured single-group c and with F (1+rho) on the same rows: own stream x1 (regenerated from the saved fits, same draws), common stream x .5, 1 and isotropic. usage: cN.py q net kinds"""
import sys; from bench2 import *
net,kinds=sys.argv[2],sys.argv[3].split(","); setnet(net); COM=SY/f"w/common_{net}.pt"; com=torch.load(COM); D1={}
def ins(k,h):
    B=b.org.layers[k//2]; o={}; hk=[B.get_submodule(ch.PATHS[t]).register_forward_pre_hook(lambda m,z,t=t:o.setdefault(t,[]).append(z[0].detach())) for t in (("q","o") if k%2==0 else ("gate","down"))]
    g=bat(lambda x:b.raw(b.org,k,x),h); [x.remove() for x in hk]; return g,[torch.cat(o[t]) for t in (("q","o") if k%2==0 else ("gate","down"))]
def ov(x,y): return float(((x*y).sum(-1)/x.square().sum(-1))[:,1:].mean())
def reads(k,h,X0,x): _,X1=ins(k,h+x); a=[ov(u,v) for u,v in zip(X0,X1)]; return a+[sum(a)/2]
def geom(k,h,X0,g,rows,gi):
    y=com[k].to(DEV).float()
    if k<2: return
    for s in (.5,1.): rows.append([k,1,s]+reads(k,h,X0,s*y))
    z=torch.randn(y.shape,generator=gi,device=DEV); rows.append([k,2,1.]+reads(k,h,X0,z0(z*(y.norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True)))))
for i,kind in enumerate(kinds):
    P=torch.load(FD/f"v3_{net}_{kind}.pt",map_location=DEV); setkind(kind); h=b.org.embed_tokens(X); d=torch.zeros_like(h); g3=torch.Generator(device=DEV).manual_seed(31); gi=torch.Generator(device=DEV).manual_seed(32); rows=[]
    for k in range(N):
        g,X0=ins(k,h); G=bat(lambda x:b.raw(b.org,k,x),h+d)-g
        if b.amp[k]==0: d=z0(d+G); h=h+g; continue
        if float(d.square().sum())>0: rows.append([k,0,1.]+reads(k,h,X0,d))
        if i==0: geom(k,h,X0,g,D1.setdefault("g",[]),gi)
        o=P[k]; e0=coder(k)(h)-g; y=d+(G if o["Qp"] is None else G-G@o["Qp"].T)+e0
        if o["Qp"] is not None: y=y+mem(o,e0+g@o["Q"].T-o["b"]*h.norm(dim=-1,keepdim=True),G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
        d=z0(y); h=h+g
    rows=np.array(rows+D1["g"]); np.save(SY/f"d/cN_{net}_{kind}.npy",rows); M=np.load(SY/f"d/mem_{net}_{kind}.npz")["rows"]; idx={(int(r[0]),int(r[1]),float(r[2])):r for r in M}; rk=lambda v:np.argsort(np.argsort(v))
    for nm,di in (("own x1",0),("common",1),("isotropic",2)):
        q=[(r,idx[int(r[0]),int(r[1]),float(r[2])]) for r in rows if int(r[1])==di and (int(r[0]),int(r[1]),float(r[2])) in idx]
        if len(q)<5: continue
        c=np.array([y[5] for _,y in q]); a_=np.array([y[4] for _,y in q]); C={"n1":[x[3] for x,_ in q],"n2":[x[4] for x,_ in q],"n12":[x[5] for x,_ in q],"F":[y[7] for _,y in q]}; LGr=np.geomspace(.02,50,400); E=((1/(1+LGr[:,None]*a_)-c)**2).mean(1); C["lam curve, fitted here"]=1/(1+LGr[E.argmin()]*a_)
        say("CN",net,kind,nm,"n",len(q),{n:("rank",round(float(np.corrcoef(rk(np.array(v)),rk(c))[0,1]),3),"rms",round(float(np.sqrt(((np.array(v)-c)**2).mean())),3),"bias",round(float(np.mean(np.array(v)-c)),3)) for n,v in C.items()})
