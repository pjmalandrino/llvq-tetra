"""One model, one UPSTREAM coder i. Every coded group ALONE. usage: probe3.py model coder [last group, test only]
diagonal (group coded by i): d, -d at .125 .25 .5 1; common part of d (token mean of each window) and own part, both signs, at .25; raw and residual.
cross (group coded by j != i, both among r3 g3i0 one1): d of i, both signs, .25, raw error, the 8 read windows.
matrices q k v gate up: lambda_d, lambda_h of E = (coded - original) times the norm's gains, token by token.
"""
import os,sys; sys.dont_write_bytecode=True; os.environ.setdefault("DEV","mps"); os.environ["HF_HUB_OFFLINE"]="1"
from pathlib import Path
S=Path(__file__).resolve().parent; sys.path[:0]=[str(S),"/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]
from lib import *; from gq2 import MOD,rtng; from ids import ids_
torch.set_num_threads(8); w,kind=sys.argv[1:3]; LAST=int(sys.argv[3]) if len(sys.argv)>3 else 999; OUT=S/f"d/{'test_' if LAST<999 else ''}{w}_{kind}.npz"
if OUT.exists(): raise SystemExit(f"{OUT.name} exists")
T,NM,NF,NS,BS=1024,8,20,4,8; SC=(.125,.25,.5,1.); CR=("r3","g3i0","one1"); common.ID,common.REV=MOD[w]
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
W1={"q":R/"theory7a/w/Q06","d":R/"synth/w/DAN","p":R/"theory7a/w/PLE","s":R/"theory7b/resp/smlinks"}
def coded(k,kind):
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
h=torch.cat([m.embed_tokens(X[i:i+BS]) for i in range(0,len(X),BS)]); d=torch.zeros_like(h); keys,rows,sums=[],[],[]; ck,cs=[],[]; mk,mv_=[],[]; say(w,kind,"windows",tuple(X.shape),"measured on",NM,"overlap with rng(0)'s first 32 windows",len(ov)); t0=time.time()
def acc(x,y): x,y=x[:,1:],y[:,1:]; return torch.stack([(x*x).sum((1,2)),(x*y).sum((1,2)),(y*y).sum((1,2))]).cpu().double().numpy()
for k in range(min(N,LAST+1)):
    o={t:m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data for t in NAMES[k%2]}; c=coded(k,kind); G0=run(k,h)
    def both(x,c=c): a=run(k,x); put_(k,c); b=run(k,x); put_(k,o); return a,b
    if k>1:
        q=h.norm(dim=-1,keepdim=True); dn=d.norm(dim=-1,keepdim=True); tt=((dn/q)**2)[MS][:,1:].cpu().double(); tmed,tmean=float(tt.median()),float(tt.mean())
        put_(k,c); e0=(run(k,h)-G0)/q; put_(k,o); gn=G0/q; Z,mu,mv,R0,_=ridge(flat(gn[FT]),flat(e0[FT]),True); f0=e0[MS]; eps=f0-mv-(gn[MS]-mu)@Z.T
        com=d[:,1:].mean(1,keepdim=True).expand_as(d).clone(); com[:,0]=0; own=d-com; fc=float((com[MS]/q[MS]).square().sum()/(d[MS]/q[MS]).square().sum())
        for nm,x,sc in (("d",d,SC),("com",com,(.25,)),("own",own,(.25,))):
            for sg in (1,-1):
                for s in sc:
                    a,b=both(h+sg*s*x); G=(a-G0)/q; e1=(b-a)/q; r=e1-e0; Zp,_,_,R1,_=ridge(flat(G[FT]),flat(r[FT]),False); ep=eps+r[MS]-G[MS]@Zp.T
                    for ver,u,v in (("residual",eps,ep),("raw",f0,e1[MS])): sums.append(acc(u,v)); keys.append((k,("-" if sg<0 else "")+nm,s,ver)); rows.append((tmed*s*s,tmean*s*s,R0,R1,fc))
        hm,qm,dm,gm=h[MS],q[MS],d[MS],G0[MS]
        for j in CR if kind in CR else ():
            if j==kind: continue
            cj=coded(k,j); put_(k,cj); ej=(run(k,hm)-gm)/qm; put_(k,o)
            for sg in (1,-1): a,b=both(hm+sg*.25*dm,cj); ck.append((k,kind,j,sg)); cs.append(acc(ej,(b-a)/qm))
        B=m.layers[k//2]; ga=(B.input_layernorm if k%2==0 else B.post_attention_layernorm).weight.data; H1,D1=hm[:,1:].reshape(-1,D),dm[:,1:].reshape(-1,D); hh,dd,hd=H1.square().sum(-1),D1.square().sum(-1),(H1*D1).sum(-1)
        for t in ("q","k","v") if k%2==0 else ("gate","up"):
            E=(c[t]-o[t])*ga; Eh,Ed=H1@E.T,D1@E.T; lh,ld=Eh.square().sum(-1)/hh,Ed.square().sum(-1)/dd; nu=2*((Eh*Ed).sum(-1)-lh*hd)/hh; de=(ld-lh)*dd/hh
            mk.append((k,t)); mv_.append([float(z) for z in ((ld/lh).median(),(-nu/de).median(),nu.cpu().double().sum(),de.cpu().double().sum(),lh.cpu().double().sum(),(ld*dd/hh).cpu().double().sum()/(dd/hh).cpu().double().sum())])
    put_(k,c); y=run(k,h+d); put_(k,o); d=d+y-G0; d[:,0]=0; h=h+G0
    if k%8==1: say("group",k,"of",N,"MPS GB",round(torch.mps.driver_allocated_memory()/2**30,1))
    if torch.mps.driver_allocated_memory()>24*2**30: torch.mps.empty_cache()
st=lambda x:np.array(x,dtype=object).astype(str)
np.savez(str(OUT)+".tmp.npz",keys=st(keys),rows=np.array(rows),sums=np.array(sums),ck=st(ck),cs=np.array(cs),mk=st(mk),mv=np.array(mv_),ntok=NM*(T-1),pm=pm); os.replace(str(OUT)+".tmp.npz",OUT); say("DONE",w,kind,round(time.time()-t0),"s")
