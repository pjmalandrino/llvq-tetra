"""Question A, step 1. For the attention of blocks 3, 14, 26: gate reproduced on held-out train windows; swap by matrix; held-out Hessian metric; errors by position; pattern against values. usage: a1.py blocks"""
from bench import *
X=train("q",32,36); n=Net("q",X); say("net ready",X.shape)
G=lambda k:load_file(str(RUN/f"synth2/w/T_gptqa8/{k:02d}.safetensors"))
def rot(x): a,b=x.chunk(2,-1); return torch.cat((-b,a),-1)
def attn(k,x,W,pat=None):
    """our own attention; returns output, pattern, logits"""
    A=n.m.layers[k//2].self_attn; B,Tt,_=x.shape; hd=A.head_dim; f=lambda t:(x@W[t].T).view(B,Tt,-1,hd)
    q=A.q_norm(f("q")).transpose(1,2); kk=A.k_norm(f("k")).transpose(1,2); v=f("v").transpose(1,2); c,s_=n.P; c,s_=c[:,None],s_[:,None]
    q=q*c+rot(q)*s_; kk=kk*c+rot(kk)*s_; r=q.shape[1]//kk.shape[1]; kk=kk.repeat_interleave(r,1); v=v.repeat_interleave(r,1)
    lg=(q@kk.transpose(-1,-2))/hd**.5; m=torch.triu(torch.full((Tt,Tt),float("-inf")),1); P=(lg+m).softmax(-1) if pat is None else pat; z=(P@v).transpose(1,2).reshape(B,Tt,-1); return z@W["o"].T,P,z
for L in [int(x) for x in sys.argv[1].split(",")]:
    k=2*L; W0={t:n.mod(k,t).weight.data.clone() for t in ATT}; C={"R":{t:rtn(W0[t],8) for t in ATT},"G":G(k),"0":W0}; C["G"]={t:C["G"][t].float() for t in ATT}
    x=n.m.layers[L].input_layernorm(n.H[k]); g,P0,z0_=attn(k,x,W0); say("block",L,"own attention against the model",float((g-n.g(k,n.H[k])).norm()/g.norm()))
    q=n.H[k+1].norm(dim=-1,keepdim=True)
    ein={t:(z0_ if t=="o" else x) for t in ATT}
    for t in ATT:
        I=ein[t]; f=lambda c,s_:float(((I@(C[c][t]-W0[t]).T)[:,s_].square().sum())/((I@W0[t].T)[:,s_].square().sum()))
        say(L,t,"held-out relative output error, positions 1..: rtn",round(f("R",slice(1,None)),5),"gptq",round(f("G",slice(1,None)),5),"| position 0: rtn",round(f("R",slice(0,1)),5),"gptq",round(f("G",slice(0,1)),5),"| weight error rtn",round(float((C["R"][t]-W0[t]).square().sum()/W0[t].square().sum()),4),"gptq",round(float((C["G"][t]-W0[t]).square().sum()/W0[t].square().sum()),4))
    say(L,"mass on position 0, mean",round(float(P0[...,1:,0].mean()),3),"median head",round(float(P0[...,1:,0].mean((0,2)).median()),3))
    def rep(nm,W,pat=None):
        o,P,_=attn(k,x,W,pat); e=o-g; e[:,0]=0; kl=n.tail(k,e); pp=(P0[...,1:,:]*((P0[...,1:,:]+1e-12).log()-(P[...,1:,:]+1e-12).log())).sum(-1).mean()
        say(L,f"{nm:22s}","KL",round(kl.mean(),5),"by window",np.round(kl,4).tolist(),"| out err over |g|2",round(float(e.square().sum()/g[:,1:].square().sum()),4),"over stream",round(float((e/q).square().sum(-1)[:,1:].mean()),6),"pattern KL",round(float(pp),4),"mass0",round(float(P[...,1:,0].mean()),3)); return kl.mean()
    mix=lambda s_:{t:C[c][t] for t,c in zip(ATT,s_)}
    for s_ in ("RRRR","GGGG","R000","G000","0R00","0G00","00R0","00G0","000R","000G","RR00","GG00","00RR","00GG","GRRR","RGRR","RRGR","RRRG","RGGG","GRGG","GGRG","GGGR"): rep(s_+" (qkvo)",mix(s_))
    # values coded, pattern original; pattern coded, values original
    for c in "RG": rep(f"{c}: pattern frozen",C[c],P0)
