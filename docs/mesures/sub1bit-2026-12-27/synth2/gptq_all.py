"""GPTQ arm on network T or R. Coder: floor.py scalar() of the repository, unchanged: rows independent, columns one by one from the last to the first, each absorbing what the later ones left through the Cholesky factor of the damped Hessian (damping .01 of the mean diagonal), uniform symmetric grid of n levels, one scale a row, no rotation; the step is the best of 7 in the Hessian metric, the scale is refitted by least squares.
Hessians: the 32 train windows of 1,024 of the bench (ALL positions, the first included: second version, after the gate of gptq.py failed), ORIGINAL stream, every matrix alone (matrices of one group are not coded in sequence). usage: gptq.py q T|R levels"""
import sys; net,n=sys.argv[2],int(sys.argv[3]); from bench2 import *
sys.path.insert(0,"/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"); import floor
from safetensors.torch import save_file
floor.STEP[6]=.7334; STEP[6]=.7334
tag=f"{net}_gptqa{n}"; out=SY/"w"/tag; out.mkdir(exist_ok=True); setnet(net); h=b.org.embed_tokens(X); LOG=[]
for k in range(N):
    B=b.org.layers[k//2]; C={}; hk=[B.get_submodule(ch.PATHS[t]).register_forward_pre_hook(lambda m,z,t=t:C.__setitem__(t,C.get(t,0)+dbl((lambda y:y.T@y)(z[0].reshape(-1,z[0].shape[-1]))))) for t in NAMES(k)]
    g=bat(lambda x:b.raw(b.org,k,x),h); [x.remove() for x in hk]; h=h+g
    if k==0: continue
    o={}
    for t in NAMES(k):
        w0=B.get_submodule(ch.PATHS[t]).weight.data; W0=w0.float().cpu().numpy().astype(np.float64); H_=(C[t]/(len(X)*T)).numpy(); m_=lambda D:float(((D@H_)*D).sum()/((W0@H_)*W0).sum())
        Q=floor.scalar(W0,H_,n,f"{k}.{t}",True,False)[0]; o[t]=torch.from_numpy(np.ascontiguousarray(Q)).float().contiguous(); e=[m_(W0-Q),m_(W0-rtn(w0,n).cpu().numpy())]
        if k//2 in (3,14,26): e.append(m_(W0-floor.scalar(W0,H_,n,f"{k}.{t}",False,False)[0]))
        LOG.append([k,"qkvo gate up down".index(t)]+(e+[np.nan])[:3]); say(k,t,"Hessian-metric relative error: gptq, rtn, same coder without feedback",[round(x,5) for x in e])
    save_file(o,str(out/f"{k:02d}.safetensors"))
L=np.array(LOG,float); np.save(SY/f"d/gate_{tag}.npy",L); say("GATE",tag,"gptq under rtn on",int((L[:,2]<L[:,3]).sum()),"of",len(L),"median ratio",round(float(np.median(L[:,2]/L[:,3])),3),"| under the coder without feedback on",int((L[:,2]<L[:,4]).sum()),"of",int(np.isfinite(L[:,4]).sum()))
