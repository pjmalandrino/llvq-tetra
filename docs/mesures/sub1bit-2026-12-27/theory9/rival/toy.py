"""CPU toy of rival.py: random pre-norm blocks, no language model. Three coders with the SAME source error C on clean inputs:
 kept     Fq = F + C frozen                      I = 0
 weights  Fq = F with perturbed weights          I as it comes
 replaced Fq(H+d) = F(H+d) + another draw of the energy of C, independent      memory 0, I large"""
import torch,numpy as np; from rival import *
torch.set_num_threads(2); torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
L,W,T,D,V=8,4,33,256,300; g=torch.Generator().manual_seed(1); rn=lambda *s:torch.randn(*s,generator=g); nrm=lambda x:x/x.norm(dim=-1,keepdim=True)*D**.5
A=[[rn(D,D)/D**.5*.35 for _ in range(2)]+[rn(D,D)/D**.5*.35] for _ in range(L)]; M=torch.tril(torch.ones(T,T)); M/=M.sum(1,keepdim=True)
def block(w,h): h=h+M@nrm(h)@w[2]; return h+torch.tanh(nrm(h)@w[0])@w[1]
org=lambda l,h:block(A[l],h); H=[rn(W,T,D)]
for l in range(L): H.append(org(l,H[-1]))
E_=rn(D,V)/D**.5; lp=(nrm(H[-1])[:,1:]@E_).log_softmax(-1); kl=lambda h:float((lp.exp()*(lp-(nrm(h)[:,1:]@E_).log_softmax(-1))).sum(-1).mean())
for amp in (.05,.2,.6):
    Aq=[[w+amp*w.square().mean().sqrt()*rn(D,D) for w in a] for a in A]; src=[block(Aq[l],H[l])-H[l+1] for l in range(L)]
    def repl(l,h):
        if torch.equal(h,H[l]): return H[l+1]+src[l]
        x=rn(*h.shape); return org(l,h)+x*src[l].norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True)
    for name,cod in (("kept",lambda l,h:org(l,h)+src[l]),("weights",lambda l,h:block(Aq[l],h)),("replaced",repl)):
        for restore in (True,False):
            n=Net(L,org,cod,H,kl,restore); rows,S=truth(n); G,Q,D_=np.nan_to_num(col(rows,"G")),col(rows,"Q"),col(rows,"D"); R=energy(n,S)
            clo=max(abs(G[l]*R[l]+Q[l]+D_[l]-R[l+1])/R[l+1] for l in range(L)); idn=np.abs(col(rows,"RI")[1:]/Q[1:]-(1+col(rows,"e_block")-2*col(rows,"c_block"))[1:]).max(); Rh=describe(rows)
            assert clo<1e-12 and idn<1e-9 and np.allclose(terms(G,Q).sum(),Rh[-1],rtol=1e-12)
            if name=="kept": assert max(float((a-b).abs().max()) for a,b in zip(S,drop_I(n)))<1e-10
            if not restore: continue
            U,K=alone(n); g2,q2,R2,S2=gains(n); br=bridges(n,g2,q2,U,K,drop_I(n)); bd=bridges(n,G,Q,U,K,S)
            print(f"amp {amp} {name:8s} closes {clo:.0e} | c {np.median(col(rows,'c_block')[1:]):.2f} e {np.median(col(rows,'e_block')[1:]):.2f} I/Q {np.median((col(rows,'RI')/Q)[1:]):.2f} | R_L {R[-1]:.4g} theirs {Rh[-1]/R[-1]:.3f} fed one block at a time {R2[-1]/R[-1]:.3f} | KL {kl(H[-1]+S[-1]):.4g} eq19 {br['eq19']/kl(H[-1]+S[-1]):.3f} lin {br['lin']/kl(H[-1]+S[-1]):.3f} drop I {kl(H[-1]+drop_I(n)[-1])/kl(H[-1]+S[-1]):.3f} eq19 with true gains {bd['eq19']/kl(H[-1]+S[-1]):.3f}")
print("exact recursion, unrolled sum and |I|^2/|C|^2 = 1 + e - 2c hold on 18 cells, position 0 restored or not; drop_I equals the assembly when the error is kept")
