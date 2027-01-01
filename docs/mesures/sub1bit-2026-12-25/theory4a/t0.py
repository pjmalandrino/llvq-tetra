from lrlib import *
for w in "qs":
    m=start(w); T=256; P=pe(m,T); O,A=splices(m,w); x=wins(T,1,0)[0]; h=m.embed_tokens(x[None])
    for L in (0,3,9):
        b=O[L]; g=torch.randn_like(h)*h.norm()/h.numel()**.5
        ref=m.layers[L](h,attention_mask=None,position_embeddings=P); mid=h+b.attn(h,P); y=mid+b.mlp(mid); say(w,L,"block formula rel diff",float((y-ref).norm()/ref.norm()))
        f=lambda h:h+b.attn(h,P); D=J(f,h.double().float(),g); 
        bd=b.swap({k:v.double() for k,v in b.W.items()}); bd.n1=bd.n1.double(); Pd=[p.double() for p in P]; fd=lambda h:h+bd.attn(h,Pd); e=1e-5; hd,gd=h.double(),g.double()
        if bd.qn is not None: bd.qn,bd.kn=bd.qn.double(),bd.kn.double()
        num=(fd(hd+e*gd)-fd(hd-e*gd))/(2*e); say("  jvp vs finite difference",float((D-num).norm()/num.norm()), "batch",float((J(f,h,torch.stack([g,2*g]),True)[1]/2-D).norm()/D.norm()))
        h=ref
