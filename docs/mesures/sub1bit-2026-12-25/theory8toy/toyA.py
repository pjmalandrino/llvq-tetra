from toyM import *
def run(i0,kind,lev):
    err=[build(i,kind,lev) for i in range(G)]; gs=list(range(i0,G))
    d={(i,s):logp(assemble(err,[s*float(j==i) for j in range(G)]))-lp for i in gs for s in (1.,-1.)}
    k=lambda e:klx(torch.log_softmax(lp+e,-1)).mean().item()
    S=sum(klx(lp+d[i,1.]).mean().item() for i in gs); mk=lambda eps:klx(logp(assemble(err,eps))).mean().item()
    a=[float(i>=i0) for i in range(G)]; Zr=mk(a); Zs=k(sum(d[i,1.] for i in gs))
    A=[];B=[]; so=[]
    for _ in range(24):
        e=[float(np.random.choice([-1,1])) if i>=i0 else 0. for i in range(G)]; A.append(mk(e)); B.append(k(sum(d[i,e[i]] for i in gs))); so.append(sum(klx(lp+d[i,e[i]]).mean().item() for i in gs))
    pr=lambda x,y:np.corrcoef(x,y)[0,1]
    print(f'net{seed} from {i0} {kind} {lev} S {S:.3f} raw {Zr:.3f} sum-of-shifts {Zs:.3f} | S/raw {S/Zr:.2f} Zsum/raw {Zs/Zr:.2f} | signs corr(Zsum,Z) {pr(B,A):.2f} corr(S,Z) {pr(so,A):.2f} mean ratio {np.mean(B)/np.mean(A):.2f} rms err {np.sqrt(np.mean((np.array(B)/np.array(A)-1)**2)):.2f} (S: {np.sqrt(np.mean((np.array(so)/np.array(A)-1)**2)):.2f})',flush=True)
if __name__=='__main__':
  for i0 in (2,0):
    for lev in (dict(m=30,r=8,ra=12),dict(m=8,r=3,ra=6),dict(m=2,r=1,ra=3)) if i0 else (dict(m=90,r=20,ra=28),dict(m=40,r=10,ra=18),dict(m=18,r=5,ra=12)):
      for kind in 'NP': run(i0,kind,lev)
