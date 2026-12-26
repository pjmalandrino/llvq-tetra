import torch,math,sys,copy,numpy as np,time
from toyT import *
torch.manual_seed(5); torch.set_grad_enabled(False)
seed=int(sys.argv[1]); net=Net(); net.load_state_dict(torch.load(f'net{seed}.pt')); src=Src()
Cx=src.batch(320,torch.Generator().manual_seed(11))[:,:-1]; Xb=src.batch(220,torch.Generator().manual_seed(12)); X=Xb[:,:-1]; SK=8
u=torch.bincount(src.batch(4000,torch.Generator().manual_seed(13)).reshape(-1),minlength=V).float()+.5; lu=(u/u.sum()).log()
G=2*NL
def logp(n,x=X,hook=None): return torch.log_softmax(n(x,hook)[:,SK:],-1)
lp=logp(net); p=lp.exp()
def klx(lq): return (p*(lp-lq)).sum(-1)
H=(p*lp).sum(-1); J=(H.mean()-(p.mean((0,1))*lp.mean((0,1))).sum()).item(); C=(p*(lp-lu)).sum(-1).mean().item()
a=lp-lu; Var=((p*a*a).sum(-1)-(p*a).sum(-1)**2).mean().item()
def lamLN(lq):
    P=p[::2];LP=lp[::2];A=a[::2];Q=lq[::2]
    def f(l):
        ll=torch.log_softmax(lu+(1-l)*A,-1); return ((P-ll.exp())*(ll-Q)).sum(-1).mean().item()
    lo,hi=(1e-3,1.6)
    if f(lo)<0:
        lo,hi=-1.,-1e-3
        if f(hi)<0 and f(lo)<0: pass
    # cross/(l) changes sign at the root: scan
    g=lambda l:f(l)/l
    lo,hi=-.9,1.6
    for _ in range(24):
        m=(lo+hi)/2; m=m if abs(m)>1e-4 else 1e-4
        if g(m)>0: lo=m
        else: hi=m
    ll=torch.log_softmax(lu+(1-lo)*A,-1); return lo,(P*(LP-ll)).sum(-1).mean().item()
def grab(n,x):   # inputs of every linear map
    d={}; hs=[]
    for i,f in enumerate(n.f):
        for nm,m in f.named_children(): hs.append(m.register_forward_hook(lambda mod,inp,out,k=(i,nm):d.__setitem__(k,(inp[0][:,1:].reshape(-1,inp[0].shape[-1]).double(),out[:,1:].reshape(-1,out.shape[-1]).double()))))
    n(x); [h.remove() for h in hs]; return d
D0=grab(net,Cx)
def gram(Z): return Z.T@Z/len(Z)+1e-5*(Z**2).mean()*torch.eye(Z.shape[1]).double()
def trunc(W,Z,r):  # rank r, weighted by input second moment
    e,Q=torch.linalg.eigh(gram(Z)); s=e.clamp_min(1e-9).sqrt(); R=(Q*s)@Q.T; Ri=(Q/s)@Q.T
    M=W.double()@R; w,Q_=torch.linalg.eigh(M@M.T); P_=Q_[:,-r:]; return P_@(P_.T@W.double())   # same truncation, by projection on the top left singular space
def ls(Z,Y,keep=None):
    if keep is None: keep=torch.arange(Z.shape[1])
    Zk=Z[:,keep]; B=torch.linalg.solve(gram(Zk),Zk.T@Y/len(Y)).T; W=torch.zeros(Y.shape[1],Z.shape[1]).double(); W[:,keep]=B; return W
def units(i,m):  # energy of what a unit writes
    Z=D0[(i,'dn')][0]; W=net.f[i].dn.weight.double(); return ((Z**2).mean(0)*(W**2).sum(0)).argsort(descending=True)[:m]
def build(i,kind,lev):  # returns dict name->new weight for group i (clean stream)
    f=net.f[i]
    if i%2==0:
        r=lev['ra']; return {k:trunc(getattr(f,k).weight,D0[(i,k)][0],r).float() for k in 'qkvo'}
    if kind=='N':
        kp=units(i,lev['m']); return {'dn':ls(D0[(i,'dn')][0],D0[(i,'dn')][1],kp).float()}
    return {k:trunc(getattr(f,k).weight,D0[(i,k)][0],lev['r']).float() for k in ('up','dn')}
def assemble(err,eps):
    n=copy.deepcopy(net)
    for i in range(G):
        if eps[i]:
            for k,w in err[i].items(): W=getattr(n.f[i],k).weight; W.copy_(W+eps[i]*(w-W))
    return n
def repaired(err,kind,lev,groups):
    n=copy.deepcopy(net)
    for i in groups:
        for k,w in err[i].items(): getattr(n.f[i],k).weight.copy_(w)
        d=grab(n,Cx); nm='o' if i%2==0 else 'dn'; Z=d[(i,nm)][0]; Y=D0[(i,nm)][1]
        if i%2 and kind=='N': W=ls(Z,Y,units(i,lev['m']))
        else: W=trunc(ls(Z,Y),Z,lev['ra'] if i%2==0 else lev['r'])
        getattr(n.f[i],nm).weight.copy_(W.float())
    return n
F_=lambda S:J*(1-math.exp(-S/J))
if __name__=='__main__':
    ent=-H.mean().item(); print(f'J {J:.3f} C {C:.3f} Var {Var:.3f} entropy {ent:.3f}')
    levels=[dict(m=300,r=64,ra=64),dict(m=230,r=48,ra=48),dict(m=170,r=36,ra=40),dict(m=110,r=26,ra=32)] if len(sys.argv)<3 else eval(sys.argv[2])
    for scope in ('all','mlp'):
      for kind in 'NP':
        for lev in levels:
          gs=list(range(G)) if scope=='all' else list(range(1,G,2))
          err=[build(i,kind,lev) for i in range(G)]; e=lambda f:[f(i) if i in gs else 0 for i in range(G)]
          sp=[];sm=[];Ls=[];Sx=0
          for i in gs:
            q=logp(assemble(err,[float(j==i) for j in range(G)])); k=klx(q); sp.append(k.mean().item()); Sx=Sx+k; Ls.append(lamLN(q)[1])
            sm.append(klx(logp(assemble(err,[-float(j==i) for j in range(G)]))).mean().item())
          S=sum(sp); out={}
          for nm,n in (('raw',assemble(err,e(lambda i:1.))),('neg',assemble(err,e(lambda i:-1.))),('rep',repaired(err,kind,lev,gs))):
            q=logp(n); out[nm]=(klx(q).mean().item(),)+lamLN(q)
          sat=[];sl=[]
          for t in range(8):
            q=logp(assemble(err,e(lambda i:float(np.random.choice([-1,1]))))); sat.append(klx(q).mean().item()); sl.append(lamLN(q)[0])
          pr=(Sx.mean()**2/(Sx**2).mean()).item(); Se=(S+sum(sm))/2
          print(f"{scope} {kind} {lev} S {S:.3f} S-/S {sum(sm)/S:.2f} PR {pr:.2f} sumL/S {sum(Ls)/S:.3f} max s {max(sp):.3f}\n    "+
            ' '.join(f"{k}: Z {v[0]:.3f} k {v[0]/S:.3f} lam {v[1]:.3f} Z/lam {v[0]/v[1]:.2f} L/Z {v[2]/v[0]:.2f} |" for k,v in out.items())+
            f" sat {np.mean(sat):.3f}({np.std(sat)/8**.5:.3f}) sat/Seven {np.mean(sat)/Se:.3f} F/S {F_(Se)/Se:.3f} Z/lam {np.mean(sat)/np.mean(sl):.2f}",flush=True)
