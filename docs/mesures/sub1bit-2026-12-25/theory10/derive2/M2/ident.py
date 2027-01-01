"""Exact identity fall = (q-p)'d - KL(q||q'), d = z - z', on the assembled HAND, 84 groups. CPU, WikiText-2 train price windows. usage: ident.py first last+1 probes
Columns of O[block, kind, window]: fall (two KLs to p), A = (q-p)'d exact, KL(q||q'), Var_q(d)/2, Alin = (q-p)'d_lin, Var_q(d_lin)/2. d_lin by central difference, step .05 (d_lin = minus the derivative in t).
Sums in float64 on the float32 logits. Probes: GN_kk/2 of ALL groups from one backward a probe: cotangent sum_t eps_t (onehot(y_t) - q_t)/sqrt(N), y_t ~ q_t, eps_t = +-1; (<G_k, e_k>)^2 is unbiased for the mean over positions of Var_q(d_lin)."""
from m2 import *
n0,n1,M=(int(a) for a in sys.argv[1:4]); X=torch.from_numpy(pr[n0:n1]); REF=refs(X); install(); H=codes_hand(); hh=.05; N=T-1; E_=head.T
O=np.zeros((NB,3,n1-n0,6)); C2=np.zeros((NB,3,n1-n0,M)); RR=np.zeros((NB,3,n1-n0)); gen=torch.Generator().manual_seed(20261231)
def sums(f0,f1,fu,ref):
    s=np.zeros(6)
    for a in range(0,N,128):
        c=slice(a,min(a+128,N)); z=f0[c]@E_; z1=f1[c]@E_; lq=z.double().log_softmax(-1); l1=z1.double().log_softmax(-1); lp=(ref[c]@E_).double().log_softmax(-1); q,p=lq.exp(),lp.exp(); d=z.double()-z1.double(); u=(fu[c]@E_).double()
        v=lambda x:((q*x*x).sum(-1)-(q*x).sum(-1)**2).sum()/2
        s+=np.array([float(x) for x in ((p*(l1-lq)).sum(),((q-p)*d).sum(),(q*(lq-l1)).sum(),v(d),((q-p)*u).sum(),v(u))])
    return s/N
for i in range(n1-n0):
    tr,ys,ins,D=[],[],[],[]
    with torch.enable_grad():                                                    # as rl.py R
        h=emb(X[i:i+1]).detach().requires_grad_(True)
        for L,b in enumerate(org.layers):
            tr.append(h.detach())
            with Put(b,H[L]): a=att(b,h); mid=h+a; m=mlp(b,mid)
            ins+=[h.detach(),mid.detach()]; ys+=[a,m]; h=st(b,mid+m)
        f=org.norm(h)[0]
    with torch.no_grad():
        for L,b in enumerate(org.layers):
            for q,g in enumerate(KINDS):
                s=2*L+(q==2)
                with Put(b,{**H[L],**pick(ORIG[L],g)}): D.append(ys[s].detach()-(mlp if q==2 else att)(b,ins[s]))
        f0=f.detach(); _,g=gt.kl_grad(f0[:-1],REF[i,:-1],head,True)
    pad=lambda g:torch.cat([g,torch.zeros_like(g[:1])]); dot=lambda G:np.array([float((G[2*(j//3)+(j%3==2)]*D[j]).double().sum()) for j in range(3*NB)]).reshape(NB,3)
    RR[:,:,i]=dot(torch.autograd.grad(f,ys,pad(g),retain_graph=True)); t=time.perf_counter()
    for k in range(M):
        with torch.no_grad():
            c=torch.zeros_like(f0)
            for a in range(0,N,256):
                w=slice(a,min(a+256,N)); q=(f0[w]@E_).softmax(-1); y=torch.multinomial(q,1,generator=gen)[:,0]; e=torch.randint(0,2,(len(y),1),generator=gen).float()*2-1; c[w]=e*(head[y]-q@head)/N**.5
        C2[:,:,i,k]=dot(torch.autograd.grad(f,ys,c,retain_graph=k<M-1))**2/2
    say("window",n0+i,"probes",M,"seconds",time.perf_counter()-t); keep=[y.detach() for y in ys]; del ys,f,h,a,m,mid
    with torch.no_grad():
        for j in range(3*NB):
            L,q=divmod(j,3); b=org.layers[L]; F_=[]
            for t in (1.,hh,-hh):
                if q<2:
                    y=ins[2*L]+keep[2*L]-t*D[j]
                    with Put(b,H[L]): y=y+mlp(b,y)
                else: y=ins[2*L+1]+keep[2*L+1]-t*D[j]
                F_.append(run(H,st(b,y),L+1)[0])
            O[L,q,i]=sums(f0,F_[0],(F_[2]-F_[1])/(2*hh),REF[i])
            if j in (0,10,83): say("  group",j,O[L,q,i],"R",RR[L,q,i])
    np.savez(OUTD/f"ident_{n0}_{n1}.npz",O=O[:,:,:i+1],C2=C2[:,:,:i+1],R=RR[:,:,:i+1]); say("window",n0+i,"done; closure max",np.abs(O[:,:,i,0]-O[:,:,i,1]+O[:,:,i,2]).max())
