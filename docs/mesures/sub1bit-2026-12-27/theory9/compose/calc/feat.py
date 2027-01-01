"""Single-group features of an arm, every group ALONE on the ORIGINAL stream: q = -<e,g>/|g|^2 (lost response), e2 = |e|^2/|g|^2, delta = e2 - q = <e, g+e>/|g|^2 (0 when the coded output is a centroid of the true one, i.e. a least-squares projection). Stream-relative weights, position 0 out: same formula as law.fitQ. Four train windows.
usage: feat.py arm [arm ..]; arms: q:rtn3 q:rtn4 q:gptqh8 q:neurons (checks), b:coded, p:half_product, p:rtn4, p:rtn3, q:coded s:coded"""
from bench import *
MODELS["p"]=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6"); M7=RUN/"theory7a/w"
import re
def weights(w,kind,k,net):
    names=ATT if k%2==0 else ("gate","up","down"); L=k//2; g="attn" if k%2==0 else "mlp"
    if kind.startswith("rtn"): return {t:rtn(net.mod(k,t).weight.data,2**int(kind[3:])) for t in names}
    if kind=="gptqh8": return load_file(str(RUN/f"synth2/w/T_gptqh8/{k:02d}.safetensors")) if k else None
    if kind=="coded": return load_file(str(SPL[w]/f"{L:02d}.{g}.coded.safetensors"))
    d=M7/{"q":"Q06","p":"PLE"}[w]
    if g=="attn": return load_file(str(d/f"{L:02d}.attn.product.safetensors"))
    return load_file(str(d/(f"{L:02d}.mlp.{kind}.safetensors" if kind in("neurons","product") else f"{kind}/{L:02d}.mlp.safetensors")))
if __name__=="__main__":
    last=None
    for a in sys.argv[1:]:
        w,kind=a.split(":")
        if w!=last: n=start(w); last=w; X=train(w,32,36); P=pe_(n,T)
        class S: pass
        s=S(); s.mod=lambda k,t:n.layers[k//2].get_submodule(PATH[t]); h=n.embed_tokens(X); R_=[]
        def g(k,h):
            b=n.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
        for k in range(2*len(n.layers)):
            o=g(k,h); W=weights(w,kind,k,s)
            if W is not None:
                O={t:s.mod(k,t).weight.data for t in W}
                for t,x in W.items(): s.mod(k,t).weight.data=x.float()
                e=g(k,h)-o; 
                for t,x in O.items(): s.mod(k,t).weight.data=x
                q=h.norm(dim=-1,keepdim=True); u,v=(o/q)[:,1:],(e/q)[:,1:]; g2=float(u.square().sum()); R_.append([k,-float((u*v).sum())/g2,float(v.square().sum())/g2])
            h=h+o
        R_=np.array(R_); np.save(HERE/f"feat_{w}_{kind}.npy",R_); A,M=R_[(R_[:,0]%2==0)&(R_[:,0]>0)],R_[R_[:,0]%2==1]
        say(a,"medians q, e2, delta | attention",np.round([np.median(A[:,1]),np.median(A[:,2]),np.median(A[:,2]-A[:,1])],3).tolist(),"MLP",np.round([np.median(M[:,1]),np.median(M[:,2]),np.median(M[:,2]-M[:,1])],3).tolist())
