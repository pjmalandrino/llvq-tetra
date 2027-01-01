"""EXTRA, POST HOC on the 0.6B (not in LINES.md): is the odd part of the shuffled displacement its token mean? Kinds: d, -d, dc (d/|h| minus its token mean), -dc, oc (shuffled dc), -oc, all renormalised token by token.
One model, one coder: every coded group ALONE under displacements of equal norm token by token. Train windows only.
usage: probe.py q|d coder      coder: r3 r4 (grouped rounding, groups of 128, min-max grid, zero point) | g3i0 (grouped GPTQ, w/<model>_g3i0) | one1 (1-bit container: MLP neurons, attention product, 1.0 b/w) | t3 t4 t5 (the TOY's rounding, one step a row, bridge)
Saves d/<model>_<coder>.npz: per group, kind, scale, version (residual, raw): per-window sums E0=|eps|^2, X=<eps,eps'>, E1=|eps'|^2, every token divided by |h|."""
import os,sys; sys.dont_write_bytecode=True; os.environ.setdefault("DEV","mps"); os.environ["HF_HUB_OFFLINE"]="1"
from pathlib import Path
S=Path(__file__).resolve().parent; sys.path[:0]=[str(S),"/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]
from lib import *; from gq2 import MOD,rtng; from ids import ids_
torch.set_num_threads(8); w,kind=sys.argv[1:3]; OUT=S/f"d/mean_{w}_{kind}.npz"
if OUT.exists(): raise SystemExit(f"{OUT.name} exists")
T,NM,NF,NS,BS=1024,8,20,4,8; SC=(.25,1.); common.ID,common.REV=MOD[w]
cal=sb.grid(ids_(w),2048); pm=np.random.default_rng(11).permutation(len(cal))[:NM+NF+NS]; X=torch.stack([torch.from_numpy(np.asarray(cal[j][:T]).copy()) for j in pm]).long().to(DEV)
ov=set(pm[:NM].tolist())&set(np.random.default_rng(0).permutation(len(cal))[:32].tolist())
m=cy.load_model(*MOD[w]).to(DEV).eval(); P=pe_(m,T); N=2*len(m.layers); NAMES=(("q","k","v","o"),("gate","up","down"))
def raw1(k,h):
    B=m.layers[k//2]; return B.self_attn(hidden_states=B.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else B.mlp(B.post_attention_layernorm(h))
def run(k,h): return torch.cat([raw1(k,h[i:i+BS]) for i in range(0,len(h),BS)])
def rtn1(W,n):                         # duel/laws.py, the toy's grid
    STEP={8:.586,16:.3352,32:.1881}; r=W.square().mean(1,keepdim=True).sqrt(); best=None
    for g in torch.linspace(.4,3,60).tolist():
        s=STEP[n]*g*r; Q=(torch.clamp(torch.floor(W/s),-(n//2),n//2-1)+.5)*s; e=(W-Q).square().sum(1,keepdim=True)
        if best is None: best=[e,Q]
        else: u=e<best[0]; best=[torch.where(u,e,best[0]),torch.where(u,Q,best[1])]
    return best[1]
W1={"q":R/"theory7a/w/Q06","d":R/"synth/w/DAN","p":R/"theory7a/w/PLE"}
def coded(k):
    B=m.layers[k//2]; L=k//2; o={t:B.get_submodule(ch.PATHS[t]).weight.data for t in NAMES[k%2]}
    if k==0: return o
    if kind[0]=="r": return {t:rtng(W,int(kind[1])) for t,W in o.items()}
    if kind[0]=="t": return {t:rtn1(W,2**int(kind[1])) for t,W in o.items()}
    x=load_file(str(S/f"w/{w}_{kind}/{L:02d}.safetensors" if kind[0]=="g" else W1[w]/(f"{L:02d}.attn.product.safetensors" if k%2==0 else f"{L:02d}.mlp.neurons.safetensors")))
    return {t:x[t].float().to(DEV) for t in o}
def put_(k,x):
    for t,v in x.items(): m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data=v
flat=lambda x:x[:,1:].reshape(-1,x.shape[-1]); n1=NF*(T-1)
dbl=lambda x:x.cpu().double(); RID=(1e-5,1e-4,1e-3,1e-2,1e-1,1.)
def ridge(u,v,center):
    """fit windows only (u,v: NF+NS windows). map from u to v; ridge chosen on the NS held-out fit windows"""
    mu,mv=(u.mean(0),v.mean(0)) if center else (0.,0.); u,v=u-mu,v-mv; A=dbl(u[:n1].T@u[:n1]); C=dbl(v[:n1].T@u[:n1]); ev,U=torch.linalg.eigh(A); BU=C@U; best=None
    for r in RID:
        Z=((BU/(ev.clamp_min(0)+r*ev.mean()))@U.T).float().to(DEV); E=float((v[n1:]-u[n1:]@Z.T).square().sum())
        if best is None or E<best[0]: best=(E,Z,r)
    return best[1],mu,mv,1-best[0]/float(v[n1:].square().sum()),best[2]
g0_=torch.Generator().manual_seed(0); rng=np.random.default_rng(0); D=m.config.hidden_size; FT=slice(NM,None); MS=slice(0,NM)
def renorm(x,dn): x=x*dn/x.norm(dim=-1,keepdim=True).clamp_min(1e-9); x[:,0]=0; return x
def shuffled(d,q,dn):                  # the toy's: d/|h| of another token, then this token's |d|; measure and fit windows permuted apart, position 0 out
    r=d/q; o=torch.zeros_like(d)
    for s in (MS,FT): y=r[s][:,1:]; n=y.shape[0]*y.shape[1]; o[s,1:]=y.reshape(n,D)[torch.from_numpy(rng.permutation(n)).to(DEV)].view(y.shape)
    return renorm(o,dn)
KINDS=("d","-d","dc","-dc","oc","-oc")
h=torch.cat([m.embed_tokens(X[i:i+BS]) for i in range(0,len(X),BS)]); d=torch.zeros_like(h); keys,rows,sums=[],[],[]; say(w,kind,"windows",tuple(X.shape),"measured on",NM,"overlap with the container's calibration windows",len(ov)); t0=time.time()
for k in range(N):
    o={t:m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data for t in NAMES[k%2]}; c=coded(k); G0=run(k,h)
    def both(x): a=run(k,x); put_(k,c); b=run(k,x); put_(k,o); return a,b
    if k>1:
        q=h.norm(dim=-1,keepdim=True); dn=d.norm(dim=-1,keepdim=True); tt=((dn/q)**2)[MS][:,1:].cpu().double(); tmed,tmean=float(tt.median()),float(tt.mean())
        put_(k,c); e0=(run(k,h)-G0)/q; put_(k,o); gn=G0/q; Z,mu,mv,R0,_=ridge(flat(gn[FT]),flat(e0[FT]),True); f0=e0[MS]; eps=f0-mv-(gn[MS]-mu)@Z.T
        u_=d/q; mu_=flat(u_).mean(0); dc=u_-mu_; ms_=float(mu_.square().sum()/flat(u_).square().sum(-1).mean()); oc=shuffled(dc*q,q,dn); dc=renorm(dc,dn); V={"d":d,"-d":-d,"dc":dc,"-dc":-dc,"oc":oc,"-oc":-oc}; rows_=ms_
        for nm in KINDS:
            for s in SC:
                a,b=both(h+s*V[nm]); G=(a-G0)/q; e1=(b-a)/q; r=e1-e0; Zp,_,_,R1,_=ridge(flat(G[FT]),flat(r[FT]),False); ep=eps+r[MS]-G[MS]@Zp.T
                for ver,x,y in (("residual",eps,ep),("raw",f0,e1[MS])):
                    x,y=x[:,1:],y[:,1:]; sums.append(torch.stack([(x*x).sum((1,2)),(x*y).sum((1,2)),(y*y).sum((1,2))]).cpu().double().numpy()); keys.append((k,nm,s,ver)); rows.append((tmed*s*s,tmean*s*s,R0,R1,rows_))
        del V
    put_(k,c); y=run(k,h+d); put_(k,o); d=d+y-G0; d[:,0]=0; h=h+G0
    if k%8==1: say("group",k,"of",N,"t med",round(rows[-1][0],4) if rows else 0,"MPS GB",round(torch.mps.driver_allocated_memory()/2**30,1))
    if torch.mps.driver_allocated_memory()>24*2**30: torch.mps.empty_cache()
np.savez(str(OUT)+".tmp.npz",keys=np.array(keys,dtype=object).astype(str),rows=np.array(rows),sums=np.array(sums),ntok=NM*(T-1),pm=pm); os.replace(str(OUT)+".tmp.npz",OUT); say("DONE",w,kind,round(time.time()-t0),"s")
