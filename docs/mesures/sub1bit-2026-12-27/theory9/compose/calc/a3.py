"""Question A, step 2: causal tests. usage: a3.py blocks. SAME test as a2.py on Pleias-350m (Llama form, no q and k norm), GPTQ coded here
(i) restore ONLY the key (value) of position 0 at run time. (ii) recode k (or v) with other calibration weights: position 0 weighted x100 / x1024; Fisher weight of the softmax, head by head: w_j = sum_i A_ij (1 - A_ij); for v the exact quadratic metric at frozen pattern, head by head: inputs sum_j A_ij x_j. (iii) damping .1, .0001. (iv) o recalibrated on the coded q k v (sequential inside the group).
Same coder everywhere: floor.scalar, 8 levels, no rotation. Calibration: the 32 windows of synth2. KL on 4 held-out train windows."""
from bench import *
MODELS["p"]=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6"); X=train("p",32,36); n=Net("p",X); Xc=train("p",0,32); A26=n.m.layers[0].self_attn; hd=A26.head_dim
nq=lambda A,y:A.q_norm(y) if getattr(A,'q_norm',None) is not None else y
nk_=lambda A,y:A.k_norm(y) if getattr(A,'k_norm',None) is not None else y
def rot(x): a,b=x.chunk(2,-1); return torch.cat((-b,a),-1)
MASK=torch.triu(torch.full((T,T),float("-inf")),1)
def attn(L,x,W,rk=None,rv=None):
    A=n.m.layers[L].self_attn; B=len(x); f=lambda t:x@W[t].T; q,kk,v=f("q"),f("k"),f("v")
    if rk is not None: kk[:,0]=(x@rk.T)[:,0]
    if rv is not None: v[:,0]=(x@rv.T)[:,0]
    s=lambda y:y.view(B,T,-1,hd); q=nq(A,s(q)).transpose(1,2); kk=nk_(A,s(kk)).transpose(1,2); v=s(v).transpose(1,2); c,s_=n.P; c,s_=c[:,None],s_[:,None]
    q=q*c+rot(q)*s_; kk=kk*c+rot(kk)*s_; r=q.shape[1]//kk.shape[1]; P=((q@kk.repeat_interleave(r,1).transpose(-1,-2))/hd**.5+MASK).softmax(-1); z=(P@v.repeat_interleave(r,1)).transpose(1,2).reshape(B,T,-1); return z@W["o"].T,P,z
BL=[int(x) for x in sys.argv[1].split(",")]; ST={}
for i in range(0,32,4):
    h=n.m.embed_tokens(Xc[i:i+4])
    for k in range(2*max(BL)+1):
        if k%2==0 and k//2 in BL: ST.setdefault(k//2,[]).append(n.m.layers[k//2].input_layernorm(h))
        if k<2*max(BL): h=h+n.g(k,h)
say("calibration streams ready")
def cod(W,H_,nm,damp=.01):
    floor.fd.DAMP=damp; Q=floor.scalar(W.double().numpy(),H_.double().numpy(),8,nm,True,False)[0]; floor.fd.DAMP=.01; return torch.from_numpy(np.ascontiguousarray(Q)).float()
for L in BL:
    k=2*L; W0={t:n.mod(k,t).weight.data.clone() for t in ATT}; Rr={t:rtn(W0[t],8) for t in ATT}; Gg={}
    x=n.m.layers[L].input_layernorm(n.H[k]); g,P0,_=attn(L,x,W0); D=x.shape[-1]; nk=W0["k"].shape[0]//hd; r=W0["q"].shape[0]//hd//nk
    Hc=torch.zeros(D,D); H0=torch.zeros(D,D); HK=torch.zeros(nk,D,D); HV=torch.zeros(nk,D,D); m0=0
    for y in ST[L]:
        _,P,_=attn(L,y,W0); Y=y.reshape(-1,D); Hc+=Y.T@Y; H0+=y[:,0].T@y[:,0]
        w=(P*(1-P)).sum(2).view(len(y),nk,r,T).sum(2)                                   # (B, kv head, j)
        for a in range(nk):
            HK[a]+=Y.T@(Y*w[:,a].reshape(-1,1)); M=(P[:,r*a:r*a+r].reshape(len(y)*r,T,T)@y.repeat_interleave(r,0)).reshape(-1,D); HV[a]+=M.T@M
    nt=32*T; Hc/=nt; H0/=nt; say(L,"hessians")
    bh=lambda W,HH,nm:torch.cat([cod(W[a*hd:a*hd+hd],HH[a]/HH[a].diagonal().mean(),nm+str(a)) for a in range(nk)])
    HO=0
    for y in ST[L]: z=attn(L,y,W0)[2].reshape(-1,W0["o"].shape[1]); HO=HO+z.T@z
    Gg={t:cod(W0[t],HO/nt if t=="o" else Hc,t) for t in ATT}
    K={"file":Gg["k"],"p0x100":cod(W0["k"],Hc+99*H0,"k"),"p0x1024":cod(W0["k"],Hc+1023*H0,"k"),"fisher":bh(W0["k"],HK,"k")}
    V={"file":Gg["v"],"p0x100":cod(W0["v"],Hc+99*H0,"v"),"p0x1024":cod(W0["v"],Hc+1023*H0,"v"),"mixed":bh(W0["v"],HV,"v")}; say(L,"coded")
    def rep(nm,W,**kw):
        o,P,_=attn(L,x,W,**kw); e=o-g; e[:,0]=0; kl=n.tail(k,e); say(L,f"{nm:34s} KL {kl.mean():.5f} se {kl.std(ddof=1)/2:.5f} | out err over |g|2 {float(e.square().sum()/g[:,1:].square().sum()):.4f} | mass on position 0 {float(P[...,1:,0].mean()):.3f} (original {float(P0[...,1:,0].mean()):.3f})"); return kl.mean()
    err=lambda W,t,s_:float(((x@(W-W0[t]).T)[:,s_]).square().sum()/((x@W0[t].T)[:,s_]).square().sum())
    for c,W in K.items(): say(L,"k",c,"relative output error 1..",round(err(W,"k",slice(1,None)),4),"at 0",round(err(W,"k",slice(0,1)),4))
    for nm,W in (("rounding",Rr),("GPTQ file",Gg)):
        rep(nm,W); rep(nm+", key of 0 restored",W,rk=W0["k"]); rep(nm+", value of 0 restored",W,rv=W0["v"]); rep(nm+", key and value of 0 restored",W,rk=W0["k"],rv=W0["v"])
    for c,W in K.items(): 
        if c!="file": rep("GPTQ with k "+c,{**Gg,"k":W})
    for c,W in V.items():
        if c!="file": rep("GPTQ with v "+c,{**Gg,"v":W})
    rep("GPTQ, k and v p0x100",{**Gg,"k":K["p0x100"],"v":V["p0x100"]}); rep("GPTQ, k and v p0x1024",{**Gg,"k":K["p0x1024"],"v":V["p0x1024"]}); F_={**Gg,"k":K["fisher"],"v":V["mixed"]}; rep("GPTQ, k fisher, v mixed",F_)
    HO=0
    for y in ST[L]: z=attn(L,y,{**W0,"q":Gg["q"],"k":Gg["k"],"v":Gg["v"]})[2].reshape(-1,W0["o"].shape[1]); HO=HO+z.T@z
    rep("GPTQ, o after coded q k v",{**Gg,"o":cod(W0["o"],HO/nt,"o")}); rep("rounding with GPTQ fisher k",{**Rr,"k":K["fisher"]})
