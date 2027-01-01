"""Coders of the duel.
(a) grouped rounding: groups of 128 along the input, asymmetric min-max grid with a zero point, b bits; step multiplier m >= 1 (step = m (max-min)/(2^b-1), so fewer of the 2^b levels are used, no clipping).
(b) grouped GPTQ on the SAME grid (steps and zero points computed once on the original weights, original column order), damping .01 of the mean diagonal, columns by decreasing Hessian diagonal.
    ind: every Hessian on the original stream, each matrix alone.  seq: true sequential, each matrix calibrated on the stream damaged by everything coded before it (q,k,v ; o ; gate,up ; down).
Every token of the calibration windows enters the Hessians, position 0 included (ordinary practice).
usage: gq.py model kind out [first]   model q|s|l|i ; kind rtn3.0 is not written here (done in the bench); kinds g3i0 g3s0 g4i1: bits, i|s, calibration seed ; first 1 = block 0's attention left original (bench), 0 = all coded (gate)"""
import os,sys
os.environ.setdefault("DEV","mps"); os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np, torch, math
GS=128
def grid(W,bits,mult=1.):
    """steps, zero points: rows x groups; W on any device"""
    r,c=W.shape; ng=math.ceil(c/GS); pad=ng*GS-c; X=torch.nn.functional.pad(W,(0,pad)).view(r,ng,GS); mn=X.amin(-1).clamp_max(0); mx=X.amax(-1).clamp_min(0); s=((mx-mn)/(2**bits-1)*mult).clamp_min(1e-12); return s,torch.round(-mn/s)
def rtng(W,bits,mult=1.):
    s,z=grid(W,bits,mult); c=W.shape[1]; g=torch.arange(c,device=W.device)//GS; S,Z=s[:,g],z[:,g]; return (torch.clamp(torch.round(W/S)+Z,0,2**bits-1)-Z)*S
def factor(H,damp=.01):
    H=H.double().cpu(); d=torch.diagonal(H).clone(); dead=d==0; H[dead,dead]=1; perm=torch.argsort(torch.diagonal(H),descending=True); H=H[perm][:,perm]; n=len(H); H[range(n),range(n)]+=damp*float(torch.diagonal(H).mean())
    M=torch.linalg.cholesky(H.flip(0,1)).flip(0,1); return perm,dead,torch.linalg.solve_triangular(M,torch.eye(n,dtype=H.dtype),upper=True).float()      # H = M M', M upper, so inverse(H) = U'U with U = inverse(M): the same factor as gq.py's without forming the inverse (gq.py failed on it once, C4, block 6)
def gptq(W,F,bits,bs=128):
    perm,dead,U=F; W=W.float().cpu(); s,z=grid(W,bits); g=torch.arange(W.shape[1])//GS; X=W.T.contiguous().clone(); X[dead]=0; X=X[perm]; S=s.T[g][perm]; Z=z.T[g][perm]; Q=torch.empty_like(X); n=2**bits-1; c=len(X)
    for a in range(0,c,bs):
        e=min(a+bs,c); X1=X[a:e].clone(); U1=U[a:e,a:e]; Er=torch.empty_like(X1)
        for i in range(e-a):
            x=X1[i]; q=(torch.clamp(torch.round(x/S[a+i])+Z[a+i],0,n)-Z[a+i])*S[a+i]; Q[a+i]=q; er=(x-q)/U1[i,i]; Er[i]=er
            if i+1<e-a: X1[i+1:].addr_(U1[i,i+1:],er,alpha=-1)
        if e<c: X[e:].addmm_(U[a:e,e:].T,Er,alpha=-1)
    O=torch.empty_like(Q); O[perm]=Q; return O.T.contiguous()
MOD={"d":("h2oai/h2o-danube3-500m-base","0ac6d9d2999a15761bf1cb03d480a1f8e2c845a6"),"p":("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6"),"q":("Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),"i":("Qwen/Qwen3-0.6B","c1899de289a04d12100db370d81485cdf75e47ca"),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"l":("unsloth/Llama-3.2-1B","9535bd9b1d1dea6acafbdc4813b728796aeb28da")}
SUB={0:(("q","k","v"),("o",)),1:(("gate","up"),("down",))}
if __name__=="__main__":
    sys.path[:0]=["/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]; from lib import *; torch.set_num_threads(8); from safetensors.torch import save_file; from ids import ids_
    w,kind,out,first=sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 1; common.ID,common.REV=MOD[w]; out.mkdir(parents=True,exist_ok=True)
    bits=int(kind[1]); seq=kind[2]=="s"; seed=int(kind[3]); NC,TC=(64,2048) if len(sys.argv)<6 else (int(sys.argv[5]),2048)
    cal=sb.grid(ids_(w,"train"),2048); pm=np.random.default_rng(11).permutation(len(cal)); X=torch.stack([torch.from_numpy(np.asarray(cal[j]).copy()) for j in pm[32+NC*seed:32+NC*(seed+1)]]).long()     # never the bench's 32 train windows (pm[:32])
    if len(sys.argv)>6: X=torch.load(sys.argv[6])[:NC,:TC].long()                     # another calibration text (C4)
    m=cy.load_model(*MOD[w]).to(DEV).eval(); P=pe_(m,TC); BS=8; say(w,kind,"calibration",tuple(X.shape),"seed",seed,"sequential" if seq else "independent")
    at=lambda B,x:B.self_attn(hidden_states=B.input_layernorm(x),attention_mask=None,position_embeddings=P)[0]; ml=lambda B,x:B.mlp(B.post_attention_layernorm(x))
    bat=lambda f,h:torch.cat([f(h[i:i+BS].to(DEV)).cpu() for i in range(0,len(h),BS)]); h=torch.cat([m.embed_tokens(X[i:i+BS].to(DEV)).cpu() for i in range(0,NC,BS)])
    def hess(B,f,h,t):
        C=[0]; k=B.get_submodule(ch.PATHS[t]).register_forward_pre_hook(lambda _,z:C.__setitem__(0,C[0]+(lambda y:y.T@y)(z[0].reshape(-1,z[0].shape[-1])).cpu().double())); [f(B,h[i:i+BS].to(DEV)) for i in range(0,len(h),BS)]; k.remove(); return C[0]/(NC*TC)
    LOG=[]
    for l,B in enumerate(m.layers):
        x_={}
        for part,f in ((0,at),(1,ml)):
            if part==0 and l==0 and first: h=h+bat(lambda x:f(B,x),h); continue
            g0=None if seq else bat(lambda x:f(B,x),h); new={}
            for ts in SUB[part]:
                H_=hess(B,f,h,ts[0]); F_=factor(H_.clone())
                for t in ts:
                    W0=B.get_submodule(ch.PATHS[t]).weight.data; Q=gptq(W0,F_,bits); new[t]=Q; wc=W0.cpu(); er=lambda D:float(((D.double()@H_)*D.double()).sum()); e1,e2=er(wc-Q),er(wc-rtng(wc,bits)); LOG.append((l,t,e1/e2))
                    if seq: B.get_submodule(ch.PATHS[t]).weight.data=Q.to(DEV)
            h=h+(bat(lambda x:f(B,x),h) if seq else g0); x_.update(new)
        save_file(x_,str(out/f"{l:02d}.safetensors"))
        if l%7==0 or l==len(m.layers)-1: say(l,"error in the Hessian metric, GPTQ over rounding:",{t:round(r,3) for a,t,r in LOG if a==l})
    r=np.array([x[2] for x in LOG]); say("DONE",w,kind,"GPTQ under rounding on",int((r<1).sum()),"of",len(r),"matrices, median ratio",round(float(np.median(r)),3))
