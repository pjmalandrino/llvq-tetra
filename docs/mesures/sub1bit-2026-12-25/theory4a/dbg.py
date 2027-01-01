from lrlib import *
m=start("s"); T=256; P=pe(m,T); O,A=splices(m,"s"); x=wins(T,1,0)[0]; V=m.embed_tokens.weight.data; h=m.embed_tokens(x[None]); fn=lambda h:rms(h,m.norm.weight.data,1e-5)
d=torch.zeros_like(h); S=None
for L in range(3):
    o,a=O[L],A[L]
    for g in ("attn","mlp"):
        f=(lambda y:y+o.attn(y,P)) if g=="attn" else (lambda y:y+o.mlp(y)); fh=(lambda y:y+a.attn(y,P)) if g=="attn" else (lambda y:y+a.mlp(y)); y=f(h); e=fh(h)-y
        S=e[None] if S is None else torch.cat([J(f,h,S,True),e[None]]); d=J(f,h,d)+e; h=y; say(L,g,float((S.sum(0)-d).norm()/d.norm()))
Z=J(fn,h,S,True); q=np.arange(5,T-1,16); z0=J(fn,h,d); say("norm",float((Z.sum(0)-z0).norm()/z0.norm())); Z=Z[:,0,q]; a=(fn(h)[0,q]@V.T).log_softmax(-1); p=a.exp()
z=z0[0,q]@V.T; mu=(p*z).sum(-1,keepdim=True); say(.5*(p*(z-mu).square()).sum(-1))
o=[]
for j in range(len(q)):
    z=Z[:,j]@V.T; c=(z@p[j]); c2=(z*p[j]).sum(-1); z1=(z-c2[:,None])*p[j].sqrt(); o.append([float(.5*(z1@z1.T).sum()),float(.5*z1.sum(0).square().sum()),float((c-c2).abs().max())])
say(o)
