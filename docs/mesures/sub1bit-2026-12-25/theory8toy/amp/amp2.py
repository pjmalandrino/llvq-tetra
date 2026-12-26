# amp.py name ...: theory6's moved-error protocol, the intact-net noise curve, sign draws and container order, on nets/<name>.pt
from net2 import *
import numpy as np,copy
torch.set_grad_enabled(False)
def go(name,order=True):
    torch.manual_seed(3); np.random.seed(3); rg=torch.Generator().manual_seed(9)
    net,c,_=load(name); src=Src(c); d=c['d']; N=2*c['L']; Cx=src.batch(260,torch.Generator().manual_seed(11))[:,:-1]; X=src.batch(128,torch.Generator().manual_seed(12))[:,:-1]; SK=8; W0=net.u.weight
    lab=lambda f:torch.log_softmax(net.u(f),-1)
    def run(n,x,adds=None,sc=None,H=None):  # adds: {group: error}; sc: rescale by |h|/|H| ; first position restored to H
        h=n.start(x); hs=[h]
        for i in range(N):
            y=n.g(i,h)
            if adds is not None and i in adds:
                e=adds[i]; y=y+(e*(h.norm(dim=-1,keepdim=True)/H[i].norm(dim=-1,keepdim=True)) if sc else e)
            h=n.add(i,h,y)
            if H is not None: h=h.clone(); h[:,0]=H[i+1][:,0]
            hs.append(h)
        return hs
    H=run(net,X); f0=net.fin(H[-1])[:,SK:].reshape(-1,d); lp=lab(f0); p=lp.exp(); cc=f0-f0.mean(0); W=cc.square().sum(); A_=torch.bincount(src.batch(1500,torch.Generator().manual_seed(13)).reshape(-1),minlength=V).float()+.5; A_=(A_/A_.sum()).log()-lp; A_=A_-(p*A_).sum(-1,keepdim=True); VF=(p*A_*A_).sum(-1).mean().item()
    ent=-(p*lp).sum(-1); G2=1-(p**2).sum(-1); C=(p*(lp-p.mean(0).log())).sum(-1).mean().item()
    def rd(h=None,f=None):
        g=net.fin(h)[:,SK:].reshape(-1,d) if f is None else f; lq=lab(g); z=g-f0; z=z-z.mean(0); D=lq-lp; md=(p*D).sum(-1,keepdim=True)
        return np.array([-(p*D).sum(-1).mean().item(),(z.square().sum()/W).item(),((p*(D-md)**2).sum(-1)/2).mean().item(),(p*A_*D).sum(-1).mean().item()/VF,-((z*cc).sum()/W).item()])
    def grab(n,x):
        D={}; hk=[m.register_forward_hook(lambda mod,i_,o,k=(i,nm):D.__setitem__(k,(i_[0][:,1:].reshape(-1,i_[0].shape[-1]).double(),o[:,1:].reshape(-1,o.shape[-1]).double()))) for i,f in enumerate(n.f) for nm,m in f.named_children()]; n(x); [q.remove() for q in hk]; return D
    D0=grab(net,Cx); gram=lambda Z:Z.T@Z/len(Z)+1e-5*(Z**2).mean()*torch.eye(Z.shape[1]).double()
    def trunc(M,Z,r):
        w,Q=torch.linalg.eigh(M.double()@gram(Z)@M.double().T); P=Q[:,-r:]; return P@(P.T@M.double())
    def ls(Z,Y,keep=None):
        keep=torch.arange(Z.shape[1]) if keep is None else keep; Zk=Z[:,keep]; B=torch.linalg.solve(gram(Zk),Zk.T@Y/len(Y)).T; M=torch.zeros(Y.shape[1],Z.shape[1]).double(); M[:,keep]=B; return M
    units=lambda i,m:((D0[(i,'dn')][0]**2).mean(0)*(net.f[i].dn.weight.double()**2).sum(0)).argsort(descending=True)[:m]
    def build(i,k,lv):
        w=build0(i,'P' if k=='R' else k,lv)
        if k=='R' or (k=='N' and i%2==0):
            nm='o' if i%2==0 else 'dn'; rr=max(1,int((lv['a'] if i%2==0 else lv['r'])*d)); n=copy.deepcopy(net)
            for kk,x in w.items(): getattr(n.f[i],kk).weight.copy_(x)
            Z=grab(n,Cx)[(i,nm)][0]; w[nm]=trunc(ls(Z,D0[(i,nm)][1]),Z,rr).float()
        return w
    def build0(i,k,lv):
        f=net.f[i]
        if i%2==0: return {n:trunc(getattr(f,n).weight,D0[(i,n)][0],max(1,int(lv['a']*d))).float() for n in 'qkvo'}
        if k=='D':
            M=torch.zeros_like(net.f[i].dn.weight); q=units(i,max(1,int(lv['m']*4*d))); M[:,q]=net.f[i].dn.weight[:,q]; return {'dn':M}
        if k=='N': return {'dn':ls(*D0[(i,'dn')],units(i,max(1,int(lv['m']*4*d)))).float()}
        return {n:trunc(getattr(f,n).weight,D0[(i,n)][0],max(1,int(lv['r']*d))).float() for n in ('up','dn')}
    def asm(err,eps):
        n=copy.deepcopy(net)
        for i in range(N):
            if eps[i]:
                for k,w in err[i].items(): M=getattr(n.f[i],k).weight; M.copy_(M+eps[i]*(w-M))
        return n
    def rep(err,k,lv):
        n=copy.deepcopy(net)
        for i in range(N):
            for kk,w in err[i].items(): getattr(n.f[i],kk).weight.copy_(w)
            D=grab(n,Cx); nm='o' if i%2==0 else 'dn'; Z=D[(i,nm)][0]; Y=D0[(i,nm)][1]
            M=ls(Z,Y,units(i,max(1,int(lv['m']*4*d)))) if (i%2 and k in 'ND') else trunc(ls(Z,Y),Z,max(1,int((lv['a'] if i%2==0 else lv['r'])*d))); getattr(n.f[i],nm).weight.copy_(M.float())
        return n
    kln=lambda n:rd(run(n,X,H=H)[-1])[0]
    # --- moved errors
    err=[build(i,'P',dict(a=.35,r=.35)) for i in range(N)]; m=asm(err,[1.]*N)
    E0=[m.g(i,H[i])-net.g(i,H[i]) for i in range(N)]
    for e in E0: e[:,0]=0
    def tail(i,e):  # one error, original net after
        y=net.g(i,H[i])+e; h=net.add(i,H[i],y); h[:,0]=H[i+1][:,0]
        for j in range(i+1,N): h=net.add(j,h,net.g(j,h)); h[:,0]=H[j+1][:,0]
        return h
    def move(e):
        r=int(torch.randint(8,T-8,(1,),generator=rg)); s=(torch.randint(0,2,(len(X),T-1,1),generator=rg)*2-1).float(); z=torch.zeros_like(e); z[:,1:]=torch.roll(e[:,1:],r,1)*s; return z
    out={}
    for mode in ('moved','place'):
        F_=[move(e) if mode=='moved' else e for e in E0]
        for tot in ((.6,1.2) if mode=='moved' else (.6,)):
            amp=[]; S=[]
            for i in range(N):
                a=1.
                for _ in range(6): 
                    k=rd(tail(i,a*F_[i])); a*=(tot/N/max(k[0],1e-9))**.5
                amp.append(a); S.append(rd(tail(i,a*F_[i])))
            S1=np.array(S); S=S1.sum(0); f1=VF/2*(S1[:,3]**2).sum(); Qr=S[2]-f1+VF/2*S[3]**2
            J=np.mean([rd(run(net,X,{i:amp[i]*(F_[i] if t==0 else move(E0[i])) for i in range(N)},sc=True,H=H)[-1]) for t in range(3 if mode=='moved' else 1)],0)
            J2=rd(run(net,X,{i:amp[i]*F_[i] for i in range(N)},sc=False,H=H)[-1]) 
            s=f'{name} {mode} sum {S[0]:.3f} factor {J[0]/S[0]:.2f} (no rescale {J2[0]/S[0]:.2f}) energy {J[1]/S[1]:.2f} KL/energy {J[0]/S[0]/(J[1]/S[1]):.2f} | chi joint {J[0]/J[2]:.2f} single {S[0]/S[2]:.2f} | E_joint {J[1]:.2f} lam sum {S[3]:.3f} joint {J[3]:.3f} shrink/E {S[4]/S[1]:.2f} | Q joint {J[2]:.3f} rebuilt {Qr:.3f} ratio {Qr/J[2]:.2f} forgetting share of Q {VF/2*J[3]**2/J[2]:.2f}'
            if mode=='moved':   # intact net only: gaussian noise on the final state (isotropic, and with the centred states' covariance)
                pass
            print(s,flush=True)
    print(f'{name} C {C:.2f} V {VF:.2f} entropy {ent.mean():.2f} impurity {G2.mean():.3f} bound {1/G2.mean():.2f} share pmax>.9 {(p.max(-1)[0]>.9).float().mean():.2f}',flush=True)
    # --- container order
    if order:
        R={}
        for k in 'NR':
            for lv in (dict(m=.5,r=.6,a=.75),dict(m=.25,r=.35,a=.5),dict(m=.12,r=.2,a=.35),dict(m=.05,r=.1,a=.2)):
                err=[build(i,k,lv) for i in range(N)]; I=lambda i,s:[s*float(i==j) for j in range(N)]
                S=sum(kln(asm(err,I(i,1.))) for i in range(N)); raw=kln(asm(err,[1.]*N)); rp=kln(rep(err,k,lv))
                sg=''
                if lv['m']==.25: Sm=sum(kln(asm(err,I(i,-1.))) for i in range(N)); sg=f" signs/S_even {np.mean([kln(asm(err,list(np.random.choice([-1.,1.],N)))) for _ in range(8)])/((S+Sm)/2):.2f}"
                R.setdefault(k,[]).append((S,raw,rp)); print(f'  {name} {k} {lv} S {S:.3f} raw {raw/S:.2f} rep {rp/S:.2f}{sg}',flush=True)
        q=[.25*C,.5*C]
        for s in q: print(f'  {name} order at S {s:.2f} (S/C {s/C:.2f}): '+' '.join(f"{nm} "+' '.join(f"{k} {np.interp(s,[a[0] for a in R[k]],[a[j]/a[0] for a in R[k]]):.2f}" for k in 'NR')+' |' for nm,j in (('raw',1),('rep',2))),flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]: go(n)
