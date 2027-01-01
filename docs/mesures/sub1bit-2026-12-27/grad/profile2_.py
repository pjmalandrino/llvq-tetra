"""usage: mirror.py  -> mirror.pt. The inherited error d of a coder and of its mirror image (weight error -dW everywhere upstream).
d_e = (d+ + d-)/2 is even in the weight error (second order), d_o = (d+ - d-)/2 odd (first order). 8 train windows, no fit, no ridge.
d_e is further split by where it was born and carried by the clean Jacobian: C = curvature of the CLEAN block under d_o, I = interaction (weight error on moved stream), O = second order of the block's own weight error."""
from glib import *
from torch.func import jvp
C=torch.load("coders.pt"); t0=time.time(); X=XX[:8]; S=lambda x:float(x[:,1:].double().sum()); gen=torch.Generator().manual_seed(7)
def twin(M,Q): return M+torch.cat([e.square().mean(1,keepdim=True).sqrt()*torch.randn(e.shape,generator=gen) for e in (Q-M).split(128,1)],1)
ARMS={a:("tw",1.) for a in("all","rand","rnd2")}; RA=np.exp(.7*np.random.default_rng(3).standard_normal(2*NB))
RB=np.exp(.7*np.random.default_rng(4).standard_normal(2*NB))
AMP=lambda a,k:{"all":1.,"mlp":1.*(k%2==1),"att":1.*(k%2==0),"early":1.*(k<18),"rand":.1*float(RA[k]),"rnd2":.1*float(RB[k])}[a]
h0=W["model.embed_tokens.weight"][X].clone(); h=h0; z=lambda:torch.zeros_like(h0); st={a:dict(p=z(),m=z(),C=z(),I=z(),O=z()) for a in ARMS}; rows=[]; inc=[h0]
def zero0(x): x[:,0]=0; return x
with torch.no_grad():
  for k in range(2*NB):
    w0=[W[n] for n in names(k)]; g=F(k,h,w0); q=h.norm(dim=-1,keepdim=True)
    err={c:[b-a for a,b in zip(w0,C[k][c])] for c in ("r3","g3")} if k else None
    def grad(f):
        with torch.enable_grad(): x=h.clone().requires_grad_(); l=f(x); G,=torch.autograd.grad(l,x)
        return float(l),G
    if k>2:
        Gs={}
        for c in ("r3","g3"): Gs[c]=grad(lambda x:.5*(((F(k,x,[a+b for a,b in zip(w0,err[c])])-F(k,x,w0))/q)[:,1:]).square().sum())
        def tapf(j):
            def f(x): tap=[]; F(k,x,w0,tap); return .5*((tap[j]/q)[:,1:]).square().sum()
            return f
        Gs["white"],Gs["act"]=grad(tapf(0)),grad(tapf(1))
        for j,nm in enumerate(("q","k","v") if k%2==0 else ("gate","up")): Gs["W_"+nm]=grad(lambda x:.5*(((rms(x,gam(k))@w0[j].T)/q)[:,1:]).square().sum())
        for a,s in st.items():
            de,do=(s["p"]+s["m"])/2,(s["p"]-s["m"])/2
            U=torch.stack([(i/q)[:,1:].reshape(-1) for i in inc]); y=(de/q)[:,1:].reshape(-1); GG=(U@U.T).double(); co=torch.linalg.solve(GG+1e-6*GG.diagonal().mean()*torch.eye(len(GG)).double(),(U@y).double()).float()
            att=zero0(sum(c*i for c,i in zip(co,inc)))
            v={"d":s["p"],"mir":s["m"],"even":de,"odd":do,"C":s["C"],"I":s["I"],"O":s["O"],"att":att}
            rows.append(dict(k=k,arm=a,t=S((s["p"]/q)**2)/(8*(T-1)),norm={n:S((x/q)**2)/S((s["p"]/q)**2) for n,x in v.items()},coef=co.numpy(),gcoef=(U@U.T).diagonal().numpy(),slope={e:{n:S(G*x)/l for n,x in v.items()} for e,(l,G) in Gs.items()}))
    for a,s in st.items():
        if k==0: continue
        c,am=ARMS[a]; dW=[am*e for e in err[c]] if c!="tw" else [AMP(a,k)*(twin(m,Q)-m) for m,Q in zip(w0,C[k]["r3"])]
        wp=[m+e for m,e in zip(w0,dW)]; wm=[m-e for m,e in zip(w0,dW)]
        gp,gm=F(k,h+s["p"],w0),F(k,h+s["m"],w0); fp,fm=F(k,h+s["p"],wp),F(k,h+s["m"],wm); own=(F(k,h,wp)+F(k,h,wm))/2-g; Ge=(gp+gm)/2-g; f=lambda x:F(k,x,w0)
        J={n:jvp(f,(h,),(s[n],))[1] for n in "CIO"}; Je=J["C"]+J["I"]+J["O"]
        s["C"]=zero0(s["C"]+J["C"]+Ge-Je); s["O"]=zero0(s["O"]+J["O"]+own); s["I"]=zero0(s["I"]+J["I"]+(fp+fm)/2-(gp+gm)/2-own)
        s["p"]=zero0(s["p"]+fp-g); s["m"]=zero0(s["m"]+fm-g)
    h=h+g; inc.append(g)
    if k%9==1: print(k,round(time.time()-t0),flush=True)
torch.save(rows,"profile2.pt"); print("DONE")
