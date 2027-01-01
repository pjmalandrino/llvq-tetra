"""The coherent channel. Per token, share of the Fisher-quadratic loss of an error along ONE direction c - z (z: original logits; c: a context-free prediction), for
c = unigram of the training text (uni), the original model's own mean log-probability (self), and a control: the logits of another random position (rand).
lambda = regression coefficient of the error on c - z: 0 = context kept, 1 = prediction replaced by c. Singles at t = 1/4 and 1, joints, and the REPAIRED model.
usage: chan2.py q|s|b"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,seq={"q":(ID,REV,H/"untrained/b1.0",H/"seqd_q"),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49",H/"untrained/smol1.0",H/"seqd_s"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1",R/"theory4b/untrained/b17",None)}[w]
common.ID,common.REV=sid,rev; S=torch.load(f"final_{w}.pt"); org=cy.load_model(sid,rev); V=org.embed_tokens.weight.data.clone(); N=S["D1.0"].shape[0]
err={k:S[k] for k in S if k.startswith("J")}
if seq is not None:
    P=pe(org,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)]); O=[]; h=org.embed_tokens(X)
    for b in org.layers: h=b(h,attention_mask=None,position_embeddings=P); O.append(h[:,0].clone())
    for L,b in enumerate(org.layers):
        for f in (d/f"{L:02d}.mlp.coded.safetensors",d/f"{L:02d}.attn.coded.safetensors",seq/f"{L:02d}.safetensors"):
            for t,x in load_file(str(f)).items(): b.get_submodule(ch.PATHS[t]).weight.data=x
    h=org.embed_tokens(X)
    for L,b in enumerate(org.layers): h=b(h,attention_mask=None,position_embeddings=P).clone(); h[:,0]=O[L]
    err["REPAIRED"]=(org.norm(h)[:,slice(5,T-1,8)].reshape(-1,h.shape[-1])-S["f0"]).half()
f0=S["f0"]; Np=len(f0); ids=torch.from_numpy(sb.split_ids(sid,rev,"train",R/"cache")[:2_000_000].astype(np.int64)); uni=torch.bincount(ids,minlength=len(V)).float()+.1; uni=(uni/uni.sum()).log()
self_=sum((f@V.T).log_softmax(-1).sum(0) for f in f0.split(64))/Np; g=torch.Generator().manual_seed(0); pi=torch.randperm(Np,generator=g)
names=[f"s{t}_{k}" for t in ("0.25","1.0") for k in range(N)]+list(err); M=len(names); acc=np.zeros((M,3,3)); q=np.zeros((M,2)); num=np.zeros((M,3)); den=np.zeros(3)
SE=torch.cat([S["D0.25"],S["D1.0"],torch.stack(list(err.values()))])
sel=range(0,Np,2)
for p in sel:
    l=f0[p]@V.T; pr=l.softmax(-1); lp=l.log_softmax(-1); Z=SE[:,p].float()@V.T; k1=(pr*(lp-(l+Z).log_softmax(-1))).sum(1).numpy(); C=(Z-(Z@pr)[:,None])*pr.sqrt(); qq=C.square().sum(1).numpy()/2; q[:,0]+=k1; q[:,1]+=qq
    dirs=torch.stack([uni-l,self_-l,f0[pi[p]]@V.T-l]); dirs=(dirs-(dirs@pr)[:,None])*pr.sqrt(); v=dirs.square().sum(1).numpy(); a=(C@dirs.T).numpy(); num+=a; den+=v; acc[:,0]+=a*a/v/2
q/=len(sel); acc/=len(sel); lam=num/den; V_=den/len(sel); np.savez(f"chan2_{w}.npz",names=names,q=q,along=acc[:,0],lam=lam,V=V_)
np.set_printoptions(precision=3,suppress=True,linewidth=200); print("V (Fisher energy of c - z): uni, self, rand",V_)
def show(n,Q,al,la): print(f"{n:22s} KL {Q[0]:.3f} quad {Q[1]:.3f} | share along uni {al[0]/Q[1]:.2f} self {al[1]/Q[1]:.2f} rand {al[2]/Q[1]:.2f} | off uni {Q[1]-al[0]:.3f} | lambda uni {la[0]:.3f} self {la[1]:.3f} rand {la[2]:.3f}")
for o,t in ((0,.25),(N,1.)):
    for nm,i in (("all",np.arange(N)),("mlp",np.arange(1,N,2)),("attn",np.arange(0,N,2))): show(f"sum singles t{t} {nm}",q[o+i].sum(0),acc[o+i,0].sum(0),lam[o+i].sum(0)); print("      1 - prod(1 - lambda)",(1-np.prod(1-lam[o+i],0)))
for j,n in enumerate(err): show(n,q[2*N+j],acc[2*N+j,0],lam[2*N+j])
x=lam[N:2*N,0]; print("lambda_k over KL_k of the single: median",np.median(x/q[N:2*N,0]),"corr of logs",np.corrcoef(np.log(np.maximum(x,1e-5)),np.log(q[N:2*N,0]))[0,1]); print("lambda(1)/lambda(1/4) summed",lam[N:2*N].sum(0)/lam[:N].sum(0))
