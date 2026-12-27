import sys; sys.argv=[sys.argv[0]]+(sys.argv[1:] or ["4","2","256"])
from real import *
t0=time.time(); ids=np.load(os.path.expanduser("~/llvq-sub1bit-runs/synth2/cache/ids_da87bfb608c1_train.npy")).ravel(); X=np.stack([ids[40000+i*9973:40000+i*9973+T] for i in range(NW)])
H=W["model.embed_tokens.weight"][X].astype(np.float32); d=np.zeros_like(H); gs=[H.copy()]; rows=[]; Q=[]
for k in range(2*NB):
    w0=[W[L(k//2,n)] for n in (AT if k%2==0 else ML)]; w1=w0 if k==0 else [rtn(m,bits) for m in w0]; g=F(k,H,w0)
    if k>1:
        hn=np.linalg.norm(H,axis=-1,keepdims=True); sl=np.s_[:,1:]
        A=np.stack([(x/hn)[sl].ravel() for x in gs[1:]],1).astype(np.float64); y=(d/hn)[sl].ravel().astype(np.float64)   # token table row excluded: d carries none of it at start
        co=np.linalg.solve(A.T@A+1e-6*np.trace(A.T@A)/A.shape[1]*np.eye(A.shape[1]),A.T@y); en=(A**2).sum(0); Q.append((k,float((en*(co<0)).sum()/en.sum()),float((en*-co).sum()/en.sum())))
        ds=np.zeros_like(d); ds[sl]=((A@co).reshape(NW,T-1,D)*hn[sl]).astype(np.float32); dr=d-ds; e0=(F(k,H,w1)-g)/hn; E0=(e0[sl]**2).sum()
        def rd(x):
            gx=F(k,H+x,w0); e1=(F(k,H+x,w1)-gx)/hn; return float((e0*e1)[sl].sum()/E0),float((e1[sl]**2).sum()/E0)
        en_=lambda x:float(((x/hn)[sl]**2).sum())
        r=[rd(s*x) for x in (d,ds,dr) for s in (.5,-.5)]; rows.append([k,en_(ds)/en_(d)]+[v for q in r for v in q])
    d=d+F(k,H+d,w1)-g; d[:,0]=0; H=H+g; gs.append(g)
R=np.array(rows); np.save("TOY/real3.npy",R); Q=np.array(Q); print("s",round(time.time()-t0))
for z,n in ((1,"MLP"),(0,"att")):
    q=R[R[:,0]%2==z]; o=lambda i:q[:,i+4+1-2+0]-q[:,i+1]  # r2(-)-r2(+)
    od={nm:q[:,2+4*j+3]-q[:,2+4*j+1] for j,nm in enumerate(("d","sig","rest"))}; oc={nm:q[:,2+4*j+2]-q[:,2+4*j] for j,nm in enumerate(("d","sig","rest"))}
    print(n,"energy share of d_sig",np.median(q[:,1]).round(3),"| odd in r2, medians",{a:round(float(np.median(v)),4) for a,v in od.items()},"| odd in c",{a:round(float(np.median(v)),4) for a,v in oc.items()},"| share sig/d: r2",np.median(od["sig"]/od["d"]).round(2),"sum ratio",round(float(od["sig"].sum()/od["d"].sum()),2),"c sum ratio",round(float(oc["sig"].sum()/oc["d"].sum()),2),round(float(oc["rest"].sum()/oc["d"].sum()),2))
print("weighted share of increments with a negative coefficient, median over groups",np.median(Q[:,1]).round(2),"mean lost share",np.round(np.median(Q[:,2]),3))
