import torch,math,numpy as np
from scipy.linalg import expm
from scipy.special import j1
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
V,d,G=512,64,24; D=torch.float64
b=-torch.log(torch.arange(1,V+1,dtype=D)+2.7); b=b-torch.logsumexp(b,0)
g0=torch.randn(6000,V,dtype=D)
g0=torch.cat([g0,-g0])
def psi(s): return torch.logsumexp(b+math.sqrt(max(s,0))*g0,1).mean().item()
def dpsi(s):
    p=torch.softmax(b+math.sqrt(s)*g0,1); return .5*(1-(p**2).sum(1).mean().item())
def kl(z,y):
    lp=torch.log_softmax(z,-1); lq=torch.log_softmax(y,-1); return (lp.exp()*(lp-lq)).sum(-1)
def lam_LN(z,y):   # path b+(1-l)(z-b); root of cross
    lp=torch.log_softmax(z,-1);p=lp.exp();lq=torch.log_softmax(y,-1);a=z-b
    f=lambda l:((p-torch.softmax(b+(1-l)*a,-1))*(torch.log_softmax(b+(1-l)*a,-1)-lq)).sum(-1).mean().item()
    lo,hi=1e-4,1.5
    for _ in range(40):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    L=kl(z,b+(1-lo)*a).mean().item(); return lo,L
def skew():
    A=np.random.randn(d,d); return (A-A.T)/math.sqrt(2*d)    # semicircle radius 2 on the imaginary axis
if __name__=='__main__':
  for sig2 in (6.,12.):
    J=2*sig2*dpsi(sig2); C=J-(psi(sig2)-psi(0)); print(f'\nsig2 {sig2} J {J:.4f} C {C:.4f}  psi(0) {psi(0):.4f}')
    for tot in (0.4,0.8,1.2):  # sum eps^2
      eps=math.sqrt(tot/G); As=[skew() for _ in range(G)]; O=[np.linalg.qr(np.random.randn(d,d))[0] for _ in range(G)]
      def chain(e): # e: per group amplitude list
        M=np.eye(d); M0=np.eye(d)
        for i in range(G): M=O[i]@(expm(e[i]*As[i])@M if e[i] else M); M0=O[i]@M0
        return torch.tensor(M0.T@M)     # pulled back
      B=skew()
      Ms={'joint':chain([eps]*G),'inv':chain([-eps]*G),'shared':torch.tensor(expm(G*eps*B))}
      for i in range(G): e=[0]*G; e[i]=eps; Ms[i]=chain(e)
      acc={k:[] for k in Ms}; bh={k:[] for k in Ms}; zz=[];yy=[];yi=[]
      for r in range(60):
        U=torch.randn(V,d,dtype=D); h=torch.randn(100,d,dtype=D); h=h/h.norm(dim=1,keepdim=True)*math.sqrt(sig2)
        z=b+h@U.T
        for k,M in Ms.items():
          y=b+(h@M.T)@U.T; acc[k].append(kl(z,y).mean().item())
          bh[k].append((-(.5*(torch.log_softmax(z,-1)+torch.log_softmax(y,-1))).logsumexp(-1)).mean().item())
        zz.append(z); yy.append(b+(h@Ms['joint'].T)@U.T); yi.append(b+(h@Ms['inv'].T)@U.T)
      m={k:np.mean(v) for k,v in acc.items()}; se=np.std(acc['joint'])/60**.5
      cos=lambda M:(torch.trace(M)/d).item()
      S=sum(m[i] for i in range(G)); pl=J*(1-np.prod([1-m[i]/J for i in range(G)])); c=cos(Ms['joint'])
      l,L=lam_LN(torch.cat(zz),torch.cat(yy)); l2,L2=lam_LN(torch.cat(zz),torch.cat(yi))
      Lth=psi((1-l)**2*sig2)-psi(sig2)+l*J
      t=G*eps
      Ls=sum(0.5*0 for i in range(G))
      l1,L1=lam_LN(torch.cat(zz),torch.cat(zz)*0+torch.cat([zz_+0 for zz_ in zz])) if False else (0,0)
      cs=[cos(Ms[i]) for i in range(G)]; Lsing=sum(psi(ci**2*sig2)-psi(sig2)+(1-ci)*J for ci in cs)
      print(f'S {S:.4f} Z {m["joint"]:.4f}({se:.4f}) kappa {m["joint"]/S:.4f} | R1 J(1-cos) {J*(1-c):.4f} | R2 product {pl:.4f} | exp form {J*(1-math.exp(-S/J)):.4f} | R3 inv {m["inv"]:.4f}')
      print(f'   R4 lam {l:.4f} 1-cos {1-c:.4f} inv {l2:.4f}; L {L:.4f} th {Lth:.4f}; L/Z {L/m["joint"]:.3f}; sum L singles/S {Lsing/S:.4f}')
      print(f'   R5 shared {m["shared"]:.4f} th {J*(1-j1(2*t)/t):.4f} J(1-cos) {J*(1-cos(Ms["shared"])):.4f} ratio/S {m["shared"]/S:.2f}')
      sb=sum(np.mean(bh[i]) for i in range(G)); print(f'   R6 Bhat joint {np.mean(bh["joint"]):.4f} th {psi(sig2)-psi(sig2*(1+c)/2):.4f} sum singles {sb:.4f} ratio {np.mean(bh["joint"])/sb:.4f}')
