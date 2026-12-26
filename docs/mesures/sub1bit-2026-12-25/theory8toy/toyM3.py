from toyM import *
gs=list(range(2,G)); e=lambda f:[f(i) if i in gs else 0 for i in range(G)]
Jx=(p*lp).sum(-1)-(p@lp.mean((0,1)))
def refitP(err,lev):
    o=[]
    for i in range(G):
        n=assemble([err[i] if j==i else {} for j in range(G)],[float(j==i) for j in range(G)]); 
        d=grab(n,Cx); nm='o' if i%2==0 else 'dn'; r=lev['ra'] if i%2==0 else lev['r']; Z=d[(i,nm)][0]
        x=dict(err[i]); x[nm]=trunc(ls(Z,D0[(i,nm)][1]),Z,r).float(); o.append(x)
    return o
def units5(q):
    k=klx(q).mean().item(); l,L=lamLN(q); bh=(-(.5*(lp+q)).logsumexp(-1)).mean().item()
    return np.array([k,-math.log(max(1-k/J,1e-3)),bh,-math.log(max(1-l,1e-3)),k-L,L,l])
def posF(err):
    Sx=sum(klx(logp(assemble(err,[c*float(j==i) for j in range(G)]))) for i in gs for c in (1.,-1.))/2
    return (Jx*(1-torch.exp(-Sx/Jx.clamp_min(1e-3)))).mean().item(),(Sx.mean()**2/(Sx**2).mean()).item()
def one(name,err,kind,lev,nd=24,rep=True):
    I=[units5(logp(assemble(err,[float(j==i) for j in range(G)]))) for i in gs]; Mi=[units5(logp(assemble(err,[-float(j==i) for j in range(G)]))) for i in gs]
    I=np.array(I);Mi=np.array(Mi);S=I[:,0].sum();E=(I+Mi).sum(0)/2; raw=units5(logp(assemble(err,e(lambda i:1.))))
    sat=np.mean([units5(logp(assemble(err,e(lambda i:float(np.random.choice([-1,1])))))) for _ in range(nd)],0)
    r=units5(logp(repaired(err,kind,lev,gs))) if rep else raw*0
    pf,pr=posF(err)
    print(f"posF/Se {pf/E[0]:.3f} PR {pr:.2f} ",end="")
    print(f"{name} {lev} S {S:.3f} S-/S {Mi[:,0].sum()/S:.2f} neff {S*S/(I[:,0]**2).sum():.1f} sumL/S {I[:,5].sum()/S:.3f} predicted_by_Cor3a {Var/2*(I[:,6]**2).sum()/S:.3f}\n   raw Z {raw[0]:.3f} k {raw[0]/S:.3f} F/S {F_(S)/S:.3f} Z/lam {raw[0]/raw[6]:.2f} L/Z {raw[5]/raw[0]:.2f} | rep Z {r[0]:.3f} k {r[0]/S:.3f} Z/lam {r[0]/max(r[6],1e-3):.2f} | sat {sat[0]:.3f} sat/Se {sat[0]/E[0]:.3f} F/Se {F_(E[0])/E[0]:.3f} lam_sat {sat[6]:.3f} lam_sum {E[6]:.3f}\n   joint/sum [KL -ln(1-KL/J) Bhat -ln(1-lam) N]: raw "+' '.join(f'{x:.2f}' for x in (raw/I.sum(0))[:5])+' | signs '+' '.join(f'{x:.2f}' for x in (sat/E)[:5]),flush=True)
if __name__=='__main__':
  for lev in eval(sys.argv[2]):
    for kind in 'NP':
        err=[build(i,kind,lev) for i in range(G)]
        if kind=='N':
            one('N',err,kind,lev)
        else:
            one('P',err,kind,lev)
