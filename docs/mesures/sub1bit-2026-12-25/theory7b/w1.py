"""Witness 1: signed errors at identical maps. CPU. Qwen3-0.6B, coded splices 1.0 b/w. usage: w1.py"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w="q"; T=1024; OUT=R/"theory7b"
org=start(w); m=start(w); n=len(org.layers); N=2*n; P=pe_(org,T); E=org.embed_tokens.weight.data; IX=torch.arange(1,T-1,4)
V=val(w,8); XA=torch.stack([x[:T] for x in V[:4]]); XB=torch.stack([x[:T] for x in V[4:]])
AMP=[1.]*N
def groups(files):
    """W_hat of every group (absolute weights)"""
    G={}
    for p in files:
        for t,x in load_file(str(p)).items(): G.setdefault(2*int(p.name[:2])+(".mlp." in p.name),{})[t]=x.float()
    return G
def load(D,ks=None):
    for k in (D if ks is None else ks):
        for t,x in D[k].items(): m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data=x
def setg(D,k,a): AMP[k]=float(a)
def out(M,k,h):
    if M is m and AMP[k]!=1.: o=raw(org,k,h); return o+AMP[k]*(raw(m,k,h)-o)
    return raw(M,k,h)
def raw(M,k,h):
    b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
fin=lambda h:org.norm(h)[:,IX].reshape(-1,h.shape[-1])
class Set:
    def __init__(s,X):
        s.H=[org.embed_tokens(X)]
        for k in range(N): s.H.append(s.H[-1]+out(org,k,s.H[-1]))
        s.e={}; s.f=fin(s.H[N]); s.lp=[(s.f[c]@E.T).log_softmax(-1) for c in chunks(len(s.f),128)]; s.y=X[:,IX+1].reshape(-1); s.nw=len(X)
    def kl(s,g):
        r=[]
        for c,lp in zip(chunks(len(g),128),s.lp): lq=(g[c]@E.T).log_softmax(-1); r.append((lp.exp()*(lp-lq)).sum(1))
        r=torch.cat(r); return float(r.mean()),r.reshape(s.nw,-1).mean(1).tolist()
    def single(s,k,keep=False):
        if k not in s.e: s.e[k]=(raw(m,k,s.H[k])-raw(org,k,s.H[k]))
        h=s.H[k+1]+AMP[k]*s.e[k]; h[:,0]=s.H[k+1][:,0]
        for j in range(k+1,N): h=h+out(org,j,h); h[:,0]=s.H[j+1][:,0]
        g=fin(h); return s.kl(g)+((g-s.f).half(),) if keep else s.kl(g)
    def joint(s,sel=None):
        h=s.H[0]
        for k in range(N): h=h+out(m if sel is None or k in sel else org,k,h); h[:,0]=s.H[k+1][:,0]
        g=fin(h); return s.kl(g)
def match(S,D,target,sg,label,a0=None,sweeps=3):
    """amplitude a of sign sg such that the single KL equals target, by secant in log a"""
    a=np.full(N,1.) if a0 is None else a0.copy(); K=np.full(N,np.nan); hist=[]
    for it in range(sweeps):
        K=np.full(N,np.nan)
        for k in sorted(D): setg(D,k,sg*a[k]); K[k]=S.single(k)[0]
        hist.append((a.copy(),K.copy())); say(label,"sweep",it,"S",round(np.nansum(K),4),"worst ratio",np.round([np.nanmin(K/target),np.nanmax(K/target)],3).tolist())
        if it==sweeps-1 or max(abs(np.nanmin(K/target)-1),abs(np.nanmax(K/target)-1))<.01: break
        p=np.full(N,2.)
        if it: da=np.log(hist[-1][0]/hist[-2][0]); p=np.where(abs(da)<.01,2.,np.log(hist[-1][1]/hist[-2][1])/np.where(abs(da)<.01,1.,da)); p=np.clip(np.nan_to_num(p,nan=2.),1.2,4.)
        a=a*(target/K)**(1/p)
    b=np.nan_to_num(np.abs(np.log(np.stack([h[1] for h in hist])/target)),nan=9.).argmin(0); return sg*np.stack([h[0] for h in hist])[b,range(N)],np.stack([h[1] for h in hist])[b,range(N)],hist
if __name__=="__main__":
    A=Set(XA); B=Set(XB); D=groups(sorted(SPL[w].glob("*.coded.safetensors"))); assert len(D)==N; load(D); say("start")
    sA=np.zeros(N); wA=[]; vp=[]; sB=np.zeros(N); wB=[]
    for k in range(N): setg(D,k,1.); x=A.single(k,True); sA[k]=x[0]; wA.append(x[1]); vp.append(x[2]); y=B.single(k); sB[k]=y[0]; wB.append(y[1])
    say("ref singles S_A",sA.sum(),"S_B",sB.sum(),"A0",sA[0],sB[0]); np.savez(OUT/"w1_ref.npz",sA=sA,sB=sB,wA=wA,wB=wB)
    a,KA,hist=match(A,D,sA,-1.,"minus"); KB=np.zeros(N); wAm=[]; wBm=[]; vm=[]
    for k in range(N): setg(D,k,a[k]); x=A.single(k,True); KA[k]=x[0]; wAm.append(x[1]); vm.append(x[2]); y=B.single(k); KB[k]=y[0]; wBm.append(y[1])
    say("matched minus: S_A",KA.sum(),"S_B",KB.sum(),"worst on A",np.round([(KA/sA).min(),(KA/sA).max()],3),"on B",np.round([(KB/sB).min(),(KB/sB).max()],3)); say("t",np.round(-a,3).tolist())
    np.savez(OUT/"w1_minus.npz",a=a,KA=KA,KB=KB,wA=wAm,wB=wBm); torch.save((torch.stack(vp),torch.stack(vm),A.f),OUT/"w1_v.pt")
    vp,vm=torch.stack(vp).float(),torch.stack(vm).float(); od=(vp-vm)/2; ev=(vp+vm)/2; Go=torch.zeros(N,N); Ge=Go.clone(); Gp=Go.clone()
    for i in range(len(A.f)):
        p=(A.f[i]@E.T).softmax(-1); r=p.sqrt()
        for v,G in ((od,Go),(ev,Ge),(vp,Gp)): z=v[:,i]@E.T; z=(z-(z@p)[:,None])*r; G+=z@z.T
    Go,Ge,Gp=[(G/len(A.f)).numpy() for G in (Go,Ge,Gp)]; np.savez(OUT/"w1_gram.npz",Go=Go,Ge=Ge,Gp=Gp); d=np.sqrt(np.diag(Go)); rho=Go/np.outer(d,d); u=rho[np.triu_indices(N,1)]
    say("odd Gram: trace/2",np.trace(Go)/2,"1'G1/2",Go.sum()/2,"mean cos",u.mean(),"rms cos",np.sqrt((u**2).mean()),"predicted sd over mean of random signs",2*np.sqrt((np.triu(Go/2,1)**2).sum())/(np.trace(Go)/2)); say("even Gram trace/2",np.trace(Ge)/2,"1'G1/2",Ge.sum()/2,"| full + Gram trace/2",np.trace(Gp)/2,"1'G1/2",Gp.sum()/2)
    rng=np.random.default_rng(7); sg=[np.ones(N),-np.ones(N)]+[rng.choice([-1.,1.],N) for _ in range(12)]; nm=["ref","allminus"]+[f"rand{i}" for i in range(12)]
    def ext(s):
        best=None
        for r in range(200):
            e=rng.choice([-1.,1.],N)
            while True:
                g=s*e*((Go-np.diag(np.diag(Go)))@e); i=g.argmin()
                if g[i]>=0: break
                e[i]*=-1
            q=e@Go@e/2
            if best is None or s*q>s*best[0]: best=(q,e.copy())
        return best[1]
    sg+=[ext(1),ext(-1)]; nm+=["max","min"]; rows=[]
    for q,e in zip(nm,sg):
        for k in range(N): setg(D,k,1. if e[k]>0 else a[k])
        ja,jb=A.joint(),B.joint(); mapA=np.where(e>0,sA,KA).sum(); mapB=np.where(e>0,sB,KB).sum(); rows.append([mapA,ja[0],mapB,jb[0],e@Go@e/2]); say(f"{q:9s} map A {mapA:.4f} joint A {ja[0]:.4f} | map B {mapB:.4f} joint B {jb[0]:.4f} | quad {e@Go@e/2:.3f} | n+ {int((e>0).sum())} | windows A {np.round(ja[1],3).tolist()} B {np.round(jb[1],3).tolist()}")
        np.savez(OUT/"w1_joint.npz",names=nm[:len(rows)],signs=np.array(sg),rows=rows)
