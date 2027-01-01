"""Witness 3: does the difference survive the recipe's kind of repair? `down` columns of the kept neurons re-solved block by block on the compressed stream (theory/seqdose_q.py without coder and without dose search: ridge on 2 held windows).
Same signs as w1 (ref, max, min). CPU. usage: w3.py name ..."""
from w1 import *
FIX={}
def mlpa(l,x,z=None):
    """signed MLP on its normalised input, plus the correction FIX on the kept activations of the compressed branch"""
    a_=AMP[2*l+1]; b=m.layers[l].mlp; o=b(x) if a_==1. else (lambda p:p+a_*(b(x)-p))(org.layers[l].mlp(x))
    return o if l not in FIX else o+(b.act_fn(b.gate_proj(x))*b.up_proj(x))@FIX[l].T
r=np.load(OUT/"w1_minus.npz"); J=np.load(OUT/"w1_joint.npz"); a=r["a"]; names=list(J["names"]); D=groups(sorted(SPL[w].glob("*.coded.safetensors"))); A=Set(XA); B=Set(XB)
cal=sb.grid(sb.split_ids(ID,REV,"train",R/"cache"),2048); W_=torch.stack([torch.from_numpy(x[:T]) for x in cal[np.random.default_rng(0).permutation(len(cal))[:26]]]); fit=24
KEEP=[np.flatnonzero(D[2*l+1]["gate"].abs().sum(1).numpy()>0) for l in range(n)]
for nm in sys.argv[1:]:
    e=np.ones(N) if nm=="ref" else J["signs"][list(["ref","allminus"]+[f"rand{i}" for i in range(12)]+["max","min"]).index(nm)]
    load(D); FIX.clear()
    for k in range(N): setg(D,k,1. if e[k]>0 else a[k])
    ja0,jb0=A.joint()[0],B.joint()[0]; S=org.embed_tokens(W_); Y=S.clone(); gain=[]
    for l in range(n):
        o=out(org,2*l,Y); ymid=Y+o; Y2=torch.cat([ymid[i:i+4]+org.layers[l].mlp(org.layers[l].post_attention_layernorm(ymid[i:i+4])) for i in range(0,26,4)]); I=KEEP[l]; b=m.layers[l]
        mid=S+out(m,2*l,S); C=0;Q=0;held=[]
        def zz(i): u=b.post_attention_layernorm(mid[i:i+1])[0]; return b.mlp.act_fn(b.mlp.gate_proj(u))*b.mlp.up_proj(u)
        for i in range(26):
            z=zz(i); q=Y2[i].norm(dim=-1,keepdim=True).reciprocal(); rr=((Y2[i]-mid[i]-mlpa(l,b.post_attention_layernorm(mid[i:i+1]))[0])*q)[1:]; zi=(z[:,I]*q)[1:]
            if i<fit: C=C+zi.T@zi; Q=Q+rr.T@zi
            else: held.append((zi,rr))
        ev,U=torch.linalg.eigh(C.double()); ev=ev.float().clamp_min(0); QU=Q@U.float(); best=(sum(float(x[1].square().sum()) for x in held),None,0); c0=best[0]
        for g in (1e-3,1e-2,1e-1,1.,10.):
            X=(QU/(ev+g*ev.mean()))@U.float().T; c=sum(float((y-z@X.T).square().sum()) for z,y in held)
            if c<best[0]: best=(c,X,g)
        if best[1] is not None: FIX[l]=torch.zeros_like(b.mlp.down_proj.weight); FIX[l][:,I]=best[1]
        S=torch.cat([mid[i:i+4]+mlpa(l,b.post_attention_layernorm(mid[i:i+4])) for i in range(0,26,4)]); S[:,0]=Y2[:,0]; Y=Y2; gain.append(best[0]/c0)
    def jf(s):
        h=s.H[0]
        for k in range(N): h=h+(out(m,k,h) if k%2==0 else mlpa(k//2,m.layers[k//2].post_attention_layernorm(h))); h[:,0]=s.H[k+1][:,0]
        return s.kl(fin(h))
    ja,jb=jf(A),jf(B); say(f"{nm:5s} before repair A {ja0:.4f} B {jb0:.4f} | after A {ja[0]:.4f} B {jb[0]:.4f} | held L2 left a block {np.round(gain,2).tolist()} | B windows",np.round(jb[1],3).tolist()); np.savez(OUT/f"w3_{nm}.npz",ja0=ja0,jb0=jb0,ja=ja[0],jb=jb[0],wA=ja[1],wB=jb[1])
