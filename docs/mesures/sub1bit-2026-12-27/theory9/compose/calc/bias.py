"""Is the constant part of the error (the same vector at every token) what makes plain rounding compose badly? usage: bias.py model:bits ..  models p s b (q was the discovery). Block 0's attention original, first position restored, 4 held-out train windows; the constant is read on 4 CALIBRATION windows, every group alone on the original stream, relative to the stream norm.
 full: the assembly. nobias: the constant removed from every group. control: every group's error scaled so that it loses the SAME energy, no direction preferred."""
from bench import *
MODELS["p"]=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6")
for a in sys.argv[1:]:
    w,bits=a.split(":"); n=Net(w,train(w,32,36)); N=n.N; W={k:{t:rtn(n.mod(k,t).weight.data,2**int(bits)) for t in (ATT if k%2==0 else ("gate","up","down"))} for k in range(1,N)}; O={k:{t:n.mod(k,t).weight.data for t in W[k]} for k in W}
    def cg(k,h):
        for t,x in W[k].items(): n.mod(k,t).weight.data=x
        y=n.g(k,h)
        for t,x in O[k].items(): n.mod(k,t).weight.data=x
        return y
    h=n.m.embed_tokens(train(w,0,4)); B={}; sh=np.zeros(N)
    for k in range(N):
        g=n.g(k,h)
        if k: e=((cg(k,h)-g)/h.norm(dim=-1,keepdim=True))[:,1:].reshape(-1,h.shape[-1]); B[k]=e.mean(0); sh[k]=float(B[k].square().sum()/e.square().sum(-1).mean())
        h=h+g
    J={}
    for mode in ("full","nobias","control"):
        h=n.H[0]
        for k in range(N):
            if k==0: g=n.g(k,h)
            else:
                g=cg(k,h)
                if mode=="nobias": g=g-B[k]*h.norm(dim=-1,keepdim=True)
                if mode=="control": o=n.g(k,h); g=o+(1-sh[k])**.5*(g-o)
            h=h+g; h[:,0]=n.H[k+1][:,0]
        J[mode]=n.klw(h)
    say("BIAS",a,"bias share, medians attention, MLP",round(np.median(sh[2::2]),3),round(np.median(sh[1::2]),3),"| joint",{m:round(float(v.mean()),4) for m,v in J.items()},"| nobias over full",round(float(J["nobias"].mean()/J["full"].mean()),3),"by window",np.round(J["nobias"]/J["full"],2).tolist(),"control over full",round(float(J["control"].mean()/J["full"].mean()),3)); del n,W,O
