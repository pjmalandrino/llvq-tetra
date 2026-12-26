"""Splits each group's fresh error f (compressed minus original output on the ORIGINAL stream). usage: split.py q|s|b [part nparts]
variants: 0 real, 1 random sign a position in place, 2 -f, 3 moved (roll + sign), 4 T = linear in the stream after the group (map fitted on 36 train half-windows), 5 R = f - T, 6 T moved, 7 R moved.
2, 4 to 7 on every third group. Then joints: all / mlp / attn, for real, sign in place, moved, T only, R only. First position restored. 4 validation windows of 1,024, positions 1::4 (as comp.py)."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
# --- copy for theory8toy/real: paths, two models, and saved vectors; the protocol lines below are theory6's
HERE=Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real"); PLE=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6")
MODELS["p"]=PLE; MODELS["x"]=PLE; SPL|={k:HERE/f"spl_{k}" for k in "pxl"}
if "l" in sys.argv[1]:
    import lib; CA=HERE/"cache"; _si=sb.split_ids; sb.split_ids=lambda a,b,c,d:_si(a,b,c,CA)
VEC={}
w=sys.argv[1]; pt,np_=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>2 else (0,1); T=1024; OUT=HERE
X=[x[:T] for x in val(w,4)]; org=start(w); m=start(w); put(m,sorted(SPL[w].glob("*.coded.safetensors"))); n=len(org.layers); N=2*n; P=pe_(org,T); XX=torch.stack(X); g0=torch.Generator().manual_seed(0)
E=(org.lm_head.weight.data if hasattr(org,"lm_head") and org.lm_head is not None else org.embed_tokens.weight.data); lu=unigram(w,len(E)); IX=torch.arange(1,T-1,4); D=E.shape[1]
def out(M,k,h):
    b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
# maps
mp=OUT/f"maps_{w}.pt"
if not mp.exists():
    cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); C0=cal[np.random.default_rng(1).permutation(len(cal))[:18]]; F0=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); y=org.embed_tokens(F0); MA=[]; tau=[]
    for k in range(N):
        A=torch.zeros(D,D,dtype=torch.float64); B=A.clone(); hold=[]; ny=[]
        for i in range(0,36,3):
            h=y[i:i+3]; a=out(org,k,h); f=out(m,k,h)-a; h2=h+a; ny.append(h2); q=h2.norm(dim=-1,keepdim=True).reciprocal(); u,v=(h2*q)[:,1:].reshape(-1,D),(f*q)[:,1:].reshape(-1,D)
            if i<30: A+=(u.T@u).double(); B+=(v.T@u).double()
            else: hold.append((u,v))
        y=torch.cat(ny); u,v=(torch.cat(t) for t in zip(*hold)); ev,U=torch.linalg.eigh(A); e0=float(v.square().sum()); best=(-9,)
        for r in (1e-3,1e-2,1e-1,1.):
            Z=(((B@U)/(ev.clamp_min(0)+r*ev.mean()))@U.T).float(); s=1-float((v-u@Z.T).square().sum())/e0
            if s>best[0]: best=(s,r,Z)
        MA.append(best[2].half()); tau.append(best[0])
    torch.save((MA,tau),mp); say(w,"maps",np.round(tau,2).tolist()); del y
MA,tau=torch.load(mp); MA=[x.float() for x in MA]
H0=[org.embed_tokens(XX)]; e=[]
for k in range(N): o=out(org,k,H0[-1]); d=out(m,k,H0[-1])-o; d[:,0]=0; e.append(d); H0.append(H0[-1]+o)
def sg(): return (torch.randint(0,2,(4,T-1,1),generator=g0)*2-1).float()
def noise(*ds):
    r=int(torch.randint(100,T-100,(1,),generator=g0)); s=sg(); o=[]
    for d in ds: z=torch.zeros_like(d); z[:,1:]=torch.roll(d[:,1:],r,1)*s; o.append(z)
    return o
def flip(d): z=torch.zeros_like(d); z[:,1:]=d[:,1:]*sg(); return z
fin=lambda h:org.norm(h)[:,IX].reshape(-1,D); f=fin(H0[N]); yy=XX[:,IX+1].reshape(-1).long(); c=f-f.mean(0); W=c.square().sum(); say(w,"start",len(f))
LG=original(f,yy,E,lu); Lc=lambda l:float(np.interp(l,LAM.numpy(),LG["L"]))
def rd(h):
    g=fin(h); kl=u=v=q=0.; n_=len(f)
    for s in chunks(n_,128):
        lp=(f[s]@E.T).log_softmax(-1); lq=(g[s]@E.T).log_softmax(-1); p=lp.exp(); d=lq-lp; kl-=float((p*d).sum()); a=lu-lp; ma=(p*a).sum(1,keepdim=True); md=(p*d).sum(1,keepdim=True); pa=p*(a-ma); u+=float((pa*d).sum()); v+=float((pa*a).sum()); q+=float((p*(d-md).square()).sum())/2
    z=g-f; z=z-z.mean(0); return [kl/n_,u/v,q/n_,float(-(z*c).sum()/W),float(z.square().sum()/W)]
def tail(h,k):
    for j in range(k,N): h=h+out(org,j,h); h[:,0]=H0[j+1][:,0]
    return h
rows=[]; wt=lambda d,k:float((d.square().sum(-1)/H0[k+1].square().sum(-1))[:,1:].mean())
for k in range(pt,N,np_):
    d=e[k]; TT=H0[k+1]@MA[k].T; TT[:,0]=0; RR=d-TT; mv=noise(d,TT,RR); V={0:d,1:flip(d),3:mv[0]}
    if k%3==0: V|={2:-d,4:TT,5:RR,6:mv[1],7:mv[2]}
    for t,x in V.items():
        hh=tail(H0[k+1]+x,k+1); rows.append([k,t,tau[k],wt(x,k)]+rd(hh))
        if t in (0,3): VEC.setdefault(t,[]).append((fin(hh)-f).half().numpy())
    if k%8<np_: say(k); np.save(OUT/f"split_{w}_{pt}.npy",np.array(rows))
np.save(OUT/f"split_{w}_{pt}.npy",np.array(rows)); say("singles"); np.savez(OUT/f"vec_{w}_{pt}.npz",**{f"v{t}":np.stack(a) for t,a in VEC.items()})
if pt==0:
    S={"f":f.half().numpy(),"y":yy.numpy(),"L":LG["L"]}
    for nm,sel in (("all",(0,1)),("mlp",(1,)),("attn",(0,))):
        for t in ("real","flip","moved","T","R","src"):
            h=H0[0]
            for k in range(N):
                o=out(org,k,h)
                if k%2 in sel:
                    if t in("real","T","R"):
                        d=out(m,k,h)-o
                        if t!="real": TT=(h+o)@MA[k].T; d=TT if t=="T" else d-TT
                    elif t=="src": d=e[k]
                    else: x=flip(e[k]) if t=="flip" else noise(e[k])[0]; d=x*(h.norm(dim=-1,keepdim=True)/H0[k].norm(dim=-1,keepdim=True))
                    o=o+d
                h=h+o; h[:,0]=H0[k+1][:,0]
            g=fin(h); s=state(f,g,yy,E,lu); S[f"{nm}_{t}"]=g.half().numpy()
            print(f"{w} JOINT {nm:4s} {t:5s} KL {s['KL']:.3f} lam {s['lamX']:.3f} L {s['KL']-s['rest']:.3f} N {s['rest']:.3f} lamF {s['lamF']:.3f} quad {s['quad']:.3f}",flush=True)
    np.savez(OUT/f"joint_{w}.npz",**S); say("joints")
