"""Bench of synth2: network T (trained 0.6B) or R (random twin), ordinary quantizers and 1-bit containers. Import after sys.argv[1] = q.
RTN rule: symmetric uniform grid without zero, 2^b levels (k+1/2)s, one step s a output row, s = the best of 60 multiples (.4 to 3) of the row rms times the Gaussian-optimal step, by squared weight error. No calibration, no feedback. rtnT = ternary {-1,0,1}s, same search.
GPTQ: floor.py scalar() of the repository, unchanged: same levels, feedback on, no rotation, Hessian from 32 train windows on the original stream, one f16 scale a row (it picks the step among 7 multiples and refits the scale by least squares).
R: every weight matrix and the (tied) token table redrawn Gaussian, zero mean, the SAME standard deviation as the trained matrix; every norm vector replaced by its own rms (same gain, no trained arrangement). seed 7."""
import sys,json; from v3 import *
import geo
NAMES=lambda k:"qkvo" if k%2==0 else ("gate","up","down")
STEP={2:1.596,3:1.224,4:.9957,8:.586,16:.3352}
def rtn(W,n):
    r=W.square().mean(1,keepdim=True).sqrt(); best=None
    for g in torch.linspace(.4,3,60).tolist():
        s=STEP[n]*g*r; Q=(torch.clamp(torch.round(W/s),-(n//2),n//2) if n%2 else torch.clamp(torch.floor(W/s),-(n//2),n//2-1)+.5)*s; e=(W-Q).square().sum(1,keepdim=True)
        if best is None: best=[e,Q]
        else: u=e<best[0]; best=[torch.where(u,e,best[0]),torch.where(u,Q,best[1])]
    return best[1]
LEV={"rtn2":4,"rtn3":8,"rtn4":16,"rtnT":3}
def randomise(m,seed=7):
    cpu=torch.Generator().manual_seed(seed); done=set()
    for nm,p in m.named_parameters():
        if id(p) in done: continue
        done.add(id(p)); x=p.data.float().cpu(); p.data=(torch.full_like(x,float(x.square().mean().sqrt())) if x.dim()==1 else torch.randn(x.shape,generator=cpu)*float(x.std())).to(p.device)
    return m
def setnet(net):
    b.net=net
    if net=="R":
        randomise(b.org); b.E=b.org.lm_head.weight.data if hasattr(b.org,"lm_head") else b.org.embed_tokens.weight.data
        for x,y in zip(b.m.parameters(),b.org.parameters()): x.data=y.data.clone()
        XV=torch.stack([x[:T] for x in val(w,8)]).to(DEV); b.H=[b.org.embed_tokens(XV)]
        for k in range(N): b.H.append(b.H[-1]+b.raw(b.org,k,b.H[-1]))
        b.f=b.fin(b.H[-1]); b.lp=[(b.f[c]@b.E.T).log_softmax(-1).half() for c in chunks(len(b.f),128)]
    g=torch.Generator().manual_seed(5); jj=[]
    for _ in range(3):
        f2=b.f[torch.randperm(len(b.f),generator=g).to(DEV)]; r=0.
        for c,lp in zip(chunks(len(b.f),128),b.lp): lp=lp.float(); r+=float((lp.exp()*(lp-(f2[c]@b.E.T).log_softmax(-1))).sum())
        jj.append(r/len(b.f))
    b.J=float(np.mean(jj)); b.ent=float(np.mean([float(-(lp.float().exp()*lp.float()).sum(-1).mean()) for lp in b.lp])); say("net",net,"J (KL between unrelated contexts)",round(b.J,4),"mean entropy",round(b.ent,3))
def setkind(kind):
    """coded weights of every group into b.m, b.e, b.amp. returns singles for the known 1-bit arms, else None"""
    b.kind=kind; rel=[]
    if b.net=="T" and kind in KD: s=geo.arm(b,kind); return s
    b.amp=np.ones(N); b.amp[0]=0; b.e={}
    for k in range(N):
        o=b.org.layers[k//2]; m=b.m.layers[k//2]; x=None
        if kind[:3]!="rtn": x=load_file(str(SY/f"w/{b.net}_{kind}"/(f"{k//2:02d}.attn.product.safetensors" if k%2==0 and kind=="neurons" else f"{k//2:02d}.mlp.neurons.safetensors" if kind=="neurons" else f"{k:02d}.safetensors"))) if k or kind=="neurons" else None
        for t in NAMES(k):
            W0=o.get_submodule(ch.PATHS[t]).weight.data; Y=W0 if k==0 else rtn(W0,LEV[kind]) if kind[:3]=="rtn" else x[t].float().to(DEV); m.get_submodule(ch.PATHS[t]).weight.data=Y.clone(); 
            if k: rel.append((t,float((Y-W0).square().sum()/W0.square().sum())))
        b.e[k]=b.raw(b.m,k,b.H[k])-b.raw(b.org,k,b.H[k])
    say(b.net,kind,"relative weight error, median by matrix",{t:round(float(np.median([v for u,v in rel if u==t])),4) for t in "q k v o gate up down".split()}); return None
def frozen(name):
    import hashlib; h=hashlib.sha256((SY/name).read_bytes()).hexdigest(); assert any(l.split()==[h,name] for l in (SY/"PREDICT.sha256").read_text().splitlines() if l.strip()),name+" not frozen"
