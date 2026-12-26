"""Ceiling, no compression involved: c = E KL(p(.|x) || pbar) = H(pbar) - E H(p), the information the context gives the original model about the
next token; and the split of (cross-entropy excess) - KL. usage: mi.py model rev"""
from common import *
sid,rev=sys.argv[1:3]; m=ch.load_model(sid,rev); T=1024
val=sb.grid(sb.split_ids(sid,rev,"validation",R/"cache"),2048); cal=sb.grid(sb.split_ids(sid,rev,"train",R/"cache"),2048); tr=cal[np.random.default_rng(0).permutation(len(cal))[-12:]]
P=m.rotary_emb(torch.zeros(1,1,m.config.hidden_size),torch.arange(T)[None])
for name,X in (("validation",val[:12]),("train",tr)):
    pb=0;ent=0;ce=0;N=0; cnt=np.zeros(m.config.vocab_size)
    for w in X:
        x=torch.from_numpy(w[:T]); h=m.embed_tokens(x[None])
        for b in m.layers: h=b(h,attention_mask=None,position_embeddings=P)
        h=m.norm(h)[0]
        for p in range(1,T-1,256):
            q=slice(p,min(p+256,T-1)); l=F.log_softmax(h[q]@m.embed_tokens.weight.T,-1); pr=l.exp(); pb=pb+pr.sum(0).double(); ent-=float((pr*l).sum()); ce-=float(l.gather(1,x[q.start+1:q.stop+1,None]).sum()); N+=len(l)
    pb=pb/N; hb=-float((pb*pb.clamp_min(1e-30).log()).sum())
    print(sid,name,f"tokens {N} H(pbar) {hb:.3f}  E H(p) {ent/N:.3f}  CE {ce/N:.3f}  c = {hb-ent/N:.3f} nat; entropy minus CE {ent/N-ce/N:+.3f}",flush=True)
