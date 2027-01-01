"""POST HOC. (1) singles of rounding 4 bits with the constant part of each error removed (0.6B, attention and MLP), so that the factor itself can be read. (2) bias share of the 1-bit kinds of theory7b/resp whose weights are on disk. usage: sbias.py"""
import sys; sys.argv=["x"]; from key import *; import feat
Xb=train("q",0,4); hb=[n.m.embed_tokens(Xb)]
for k in range(N): hb.append(hb[-1]+n.g(k,hb[-1]))
def share(k,W):
    h=hb[k]; e=((group(k,h,W,None)-(hb[k+1]-h))/h.norm(dim=-1,keepdim=True))[:,1:].reshape(-1,h.shape[-1]); m=e.mean(0); return m,float(m.square().sum()/e.square().sum(-1).mean())
W=wts("rtn4"); s=np.zeros(N)
for k in range(1,N): B,_=share(k,W[k]); h=n.H[k]; e=group(k,h,W[k],None)-(n.H[k+1]-h)-B*h.norm(dim=-1,keepdim=True); s[k]=n.tail(k,e).mean()
np.save(HERE/"sbias_rtn4.npy",s); say("SBIAS rtn4, bias removed: S'",round(s.sum(),4),"attention",round(s[2::2].sum(),4),"MLP",round(s[1::2].sum(),4))
RS=RUN/"theory7b/resp/w_q"; ks=range(1,N,2); at=[share(k,{t:v.float() for t,v in feat.weights("q","neurons",k,n).items()})[1] for k in range(2,N,2)]; say("SHARE attention, coded products",round(np.median(at),3))
for kd in ("neurons","product","rdelr","gausr","rdel","gaus"):
    r=[]
    for k in ks:
        L=k//2
        if kd in("neurons","product"): x=feat.weights("q",kd,k,n)
        elif kd in("rdelr","gausr"): x=load_file(str(RS/f"{L:02d}.{kd}.safetensors"))
        else:                                                                   # blib.load, same generator
            g=torch.Generator().manual_seed(1000+L); x={t:n.mod(k,t).weight.data for t in("up","gate","down")}
            if kd=="rdel": d=x["down"].clone(); d[:,torch.randperm(d.shape[1],generator=g)[:d.shape[1]//2]]=0; x={**x,"down":d}
            else: x={t:v+.3*v.norm()/(v.numel()**.5)*torch.randn(v.shape,generator=g) for t,v in x.items()}
        r.append(share(k,{t:x[t].float() if t in x else n.mod(k,t).weight.data for t in("up","gate","down")})[1])
    say("SHARE MLP",kd,round(np.median(r),3))
