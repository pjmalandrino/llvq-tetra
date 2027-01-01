"""Which nonlinearity of the CLEAN blocks makes d_e? The curvature part C split, block by block, into N (the pre-norm's denominator moves), P (the attention pattern moves), M (the MLP's gate times up). Each is carried on by the clean Jacobian. Arms: r3, g3, one random twin."""
from glib import *
from torch.func import jvp
C=torch.load("coders.pt"); X=XX[:8]; S=lambda x:float(x[:,1:].double().sum()); gen=torch.Generator().manual_seed(7); t0=time.time()
def twin(M,Q): return M+torch.cat([e.square().mean(1,keepdim=True).sqrt()*torch.randn(e.shape,generator=gen) for e in (Q-M).split(128,1)],1)
def pat(i,y,w):
    s=y.shape[:2]; q=rot(rms((y@w[0].T).reshape(*s,NH,HD),W[L(i,"self_attn.q_norm")]).transpose(1,2)); k=rot(rms((y@w[1].T).reshape(*s,NK,HD),W[L(i,"self_attn.k_norm")]).transpose(1,2)).repeat_interleave(NH//NK,1)
    return (q@k.transpose(2,3)/HD**.5+MASK).softmax(-1)
def att(i,yv,A,w): s=yv.shape[:2]; v=(yv@w[2].T).reshape(*s,NK,HD).transpose(1,2).repeat_interleave(NH//NK,1); return (A@v).transpose(1,2).reshape(*s,-1)@w[3].T
def var(k,h,x,w):   # (full, norm frozen, norm and pattern frozen)
    G=gam(k); den=(h.square().mean(-1,keepdim=True)+EPS).sqrt(); y=x/den*G; i=k//2
    if k%2: f=(torch.nn.functional.silu(y@w[0].T)*(y@w[1].T))@w[2].T; return F(k,x,w),f,None
    return F(k,x,w),att(i,y,pat(i,y,w),w),att(i,y,pat(i,h/den*G,w),w)
h=W["model.embed_tokens.weight"][X].clone(); z=lambda:torch.zeros_like(h); st={a:dict(p=z(),m=z(),N=z(),P=z(),M=z(),R=z()) for a in("r3","g3","tw")}; rows=[]
def z0(x): x[:,0]=0; return x
with torch.no_grad():
  for k in range(2*NB):
    w0=[W[n] for n in names(k)]; g=F(k,h,w0); q=h.norm(dim=-1,keepdim=True)
    if k>1:
        def grad(f):
            with torch.enable_grad(): x=h.clone().requires_grad_(); l=f(x); G,=torch.autograd.grad(l,x)
            return float(l),G
        def fa(x): tap=[]; F(k,x,w0,tap); return .5*((tap[1]/q)[:,1:]).square().sum()
        Gs={"r3":grad(lambda x:.5*(((F(k,x,C[k]["r3"])-F(k,x,w0))/q)[:,1:]).square().sum()),"act":grad(fa)}
        for a,s in st.items():
            v={n:s[n] for n in "NPMR"}; v["even"]=(s["p"]+s["m"])/2; rows.append((k,a,{e:{n:S(G*x)/l for n,x in v.items()} for e,(l,G) in Gs.items()}))
    for a,s in st.items():
        if k==0: continue
        w1=[twin(m,Q) for m,Q in zip(w0,C[k]["r3"])] if a=="tw" else C[k][a]; wm=[2*m-e for m,e in zip(w0,w1)]
        vp,vm=var(k,h,h+s["p"],w0),var(k,h,h+s["m"],w0); ev=[None if u is None else (u+w)/2-g for u,w in zip(vp,vm)]; f=lambda x:F(k,x,w0); J={n:jvp(f,(h,),(s[n],))[1] for n in "NPMR"}; Je=sum(J.values())
        # local curvature: full minus the block's linear answer to d_e; linear answer under a frozen norm differs, so take it at the frozen block
        de=(s["p"]+s["m"])/2
        if k%2: lin=jvp(lambda x:var(k,h,x,w0)[1],(h,),(de,))[1]; M=ev[1]-lin; P=0*M; N=(ev[0]-Je)-M
        else: lin=jvp(lambda x:var(k,h,x,w0)[1],(h,),(de,))[1]; P=ev[1]-lin; M=0*P; N=(ev[0]-Je)-P
        fp,fm=F(k,h+s["p"],w1),F(k,h+s["m"],wm); tot=(fp+fm)/2-g
        s["N"]=z0(s["N"]+J["N"]+N); s["P"]=z0(s["P"]+J["P"]+P); s["M"]=z0(s["M"]+J["M"]+M); s["R"]=z0(s["R"]+J["R"]+tot-ev[0]); s["p"]=z0(s["p"]+fp-g); s["m"]=z0(s["m"]+fm-g)
    h=h+g
print("time",round(time.time()-t0)); torch.save(rows,"mech.pt")
for z_,n in((1,"MLP"),(0,"ATT")):
  for e in("r3","act"):
    for a in st:
      Q=[r[2][e] for r in rows if r[1]==a and r[0]%2==z_]; T=sum(x["even"] for x in Q); print(n,"energy",e,"d of",a,"shares of the summed even slope:",{c:round(sum(x[c] for x in Q)/T,2) for c in "NPMR"},"| groups where negative",{c:sum(x[c]<0 for x in Q) for c in "NPMR"})
