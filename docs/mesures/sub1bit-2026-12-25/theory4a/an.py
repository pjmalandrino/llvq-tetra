import numpy as np,sys,os
H=os.path.expanduser("~/llvq-sub1bit-runs/")
for w,n,c,t in (("q",28,"compose.npz","traj_q.npy"),("s",32,"compose_smol.npz","traj_s.npy")):
    p=f"lr_{w}.npz" if os.path.exists(f"lr_{w}.npz") else f"lr_{w}_part.npz"
    if not os.path.exists(p): continue
    z=np.load(p); G=z["G"]; nw=z["res"].shape[1]; ix=[0,1,4,5][:nw]; C=np.load(H+"theory/"+c); d=np.diag(G)/2
    tr=np.array([[C[f"1 {L} {g} coded"][ix,0].mean() for g in ("attn","mlp")] for L in range(n)]).ravel(); sk=z["sk"].mean(0)
    print("==",w,"windows",nw,"mean KL",z["res"].mean(1).round(3),"quad",z["quad"].mean(1).round(3)); print("true singles S",tr.sum().round(3),"joint true",C["J coded all"][ix,0].mean().round(3),"first-order singles quad",d.sum().round(3),"via readout",sk.sum().round(3),"first-order joint",(.5*G.sum()).round(3),"ratio",(G.sum()/np.trace(G)).round(3))
    k=np.arange(n); print(" true/first by group: attn0",(tr[0]/d[0]).round(2),"mlp0",(tr[1]/d[1]).round(2),"attn rest",(tr[2::2].sum()/d[2::2].sum()).round(2),"mlp rest",(tr[3::2].sum()/d[3::2].sum()).round(2),"rank corr",np.corrcoef(np.argsort(np.argsort(tr)),np.argsort(np.argsort(d)))[0,1].round(2),"log corr",np.corrcoef(np.log(tr),np.log(d))[0,1].round(2))
    cum=np.array([.5*G[:2*L+2,:2*L+2].sum() for L in range(n)]); U=np.load(H+"theory2/"+t)[:,0][:,ix].mean(1)
    qs=np.array_split(k,4); g=lambda x:np.array([np.diff(np.r_[0,x])[i].sum() for i in qs]); s2=lambda v:np.array([v.reshape(n,2)[i].sum() for i in qs])
    print(" growth by quarter: measured KL",g(U).round(3),"first-order quad",g(cum).round(3)," map true",s2(tr).round(3),"first diag",s2(d).round(3)); print("  amplification measured/map",(g(U)/s2(tr)).round(2),"first-order/first diag",(g(cum)/s2(d)).round(2),"first-order joint/true map",(g(cum)/s2(tr)).round(2)); print("  cumulative ratio first/measured at quarter ends",[(cum[i[-1]]/U[i[-1]]).round(2) for i in qs])
    e,o=np.arange(0,2*n,2),np.arange(1,2*n,2); f=lambda i,j:.5*G[np.ix_(i,j)].sum(); print(" attn: diag",d[e].sum().round(3),"joint",f(e,e).round(3),"mlp diag",d[o].sum().round(3),"joint",f(o,o).round(3),"cross",(2*f(e,o)).round(3))
    cs=G/np.sqrt(np.outer(np.diag(G),np.diag(G))); a=cs[~np.eye(2*n,dtype=bool)]; print(" mean cosine",a.mean().round(4),"sd",a.std().round(3)); q4=[np.r_[2*i,2*i+1] for i in qs]; print(" cross terms between quarters\n",np.array([[f(x,y) for y in q4] for x in q4]).round(3)); print(" block0-with-rest cross",(2*f(np.arange(2),np.arange(2,2*n))).round(3),"attn0 with rest",(2*f([0],np.arange(1,2*n))).round(3)); r=z["rel"].mean(0); print(" rel err energy by block LL",r[::4,0].round(3)," FR",r[::4,-1].round(3))
