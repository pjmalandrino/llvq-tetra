"""First position stored exactly, once, and taken out of the codes. Extends metric_ls.py; same options.

From the first block S whose entering first-position state is a constant, the key (before its norm) and value of position 0 are
stored vectors, and so is that position's state at every block output (only the last one is ever read by a decoder). In blocks >= S
no Hessian, metric or loss sees position 0. In block S-1 the stages after q, k, v do not either (its output there is stored).
S by rule: smallest block from which, in every later block, the constant's own error on key and value (energy around the
median vector, mean over held-out one-token sequences) stays below the error the factor code makes on the same two vectors.
--sink-train: the stored k0, v0 get one multiplicative factor an entry, trained with the scales (they are stored anyway: 0 bit)."""
import os, sys, argparse, json
from pathlib import Path
sys.dont_write_bytecode=True
def own(argv):
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument("--sink-start",type=int); p.add_argument("--sink-train",action="store_true")
    return p.parse_known_args(argv)
if __name__=="__main__":
    OWN,REST=own(sys.argv[1:]); os.environ["HF_HUB_OFFLINE"]="1"
    _p=argparse.ArgumentParser(add_help=False); _p.add_argument("--threads",type=int,default=4)      # before numpy and torch are imported
    for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[v]=str(_p.parse_known_args(REST)[0].threads)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sandbox as sb, numpy as np, torch
import metric as mt, metric_ls as ml
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
fd=sb.fd

class Store(torch.nn.Module):
    """k0, v0 (constants, times a trainable factor an entry) and the state leaving the block."""
    def __init__(s,k=None,v=None,h=None):
        super().__init__(); s.k,s.v,s.h=k,v,h
        if k is not None:
            s.k_norm=torch.nn.Module(); s.k_norm.weight=torch.nn.Parameter(torch.ones_like(k),requires_grad=False)
            s.v_norm=torch.nn.Module(); s.v_norm.weight=torch.nn.Parameter(torch.ones_like(v),requires_grad=False)

def first(o,c):
    return torch.cat([c.expand(o.shape[0],1,-1).to(o.dtype),o[:,1:]],1)

def install(block):
    """Persistent hooks. The projection modules are swapped during training, so theirs are set lazily."""
    st=block.sink
    def out(_m,_a,o):
        return first(o,st.h) if st.h is not None else o
    block.register_forward_hook(out)
    if st.k is None: return
    def lazy(att,_a,_k):
        for t in "kv":
            m=getattr(att,t+"_proj")
            if not getattr(m,"_sink",False):
                m._sink=True
                m.register_forward_hook(lambda _m,_i,o,t=t: first(o,getattr(st,t)*getattr(st,t+"_norm").weight),prepend=True)
    block.self_attn.register_forward_pre_hook(lazy,with_kwargs=True)

@torch.no_grad()
def constants(model,ids,pe1):
    """Original model on one-token sequences: the median key, value and leaving state of every block, and the energy around them."""
    x=model.embed_tokens(torch.from_numpy(ids).to(sb.device_of(model))[:,None]); n=len(ids)-len(ids)//10; C=[]
    for b in model.layers:
        z=b.input_layernorm(x); K,V=b.self_attn.k_proj(z)[:,0],b.self_attn.v_proj(z)[:,0]
        x=b(x,attention_mask=None,position_embeddings=pe1); H=x[:,0]
        med=[q[:n].cpu().median(0).values.to(q.device) for q in (K,V,H)]
        err=[float(((q[n:]-c).square().sum(1)/q[n:].square().sum(1)).mean()) for q,c in zip((K,V,H),med)]
        C.append((*med,err))
    return C

class SinkBox(ml.MetricLSBox):
    start_block=None; train_sink=False; consts=None
    def free(self): return self.start_block is not None and self.L>=self.start_block
    def start_firsts(self,ids):
        super().start_firsts(ids)
        C=self.consts=constants(self.model,ids,self.pe1); S=self.start_block
        if S is None:
            # the code's own error on k0, v0 at this budget: untrained plain coding of k, v of each block, read on the constant
            S=self.rule(ids)
        self.start_block=S; self.place(S)
        np.savez(self.out/"sink0.npz",start=S,err=np.array([c[3] for c in C]))
        self.log(f"sink stored from block {S}; energy around the constant (k, v, leaving state) "+" ".join(f"{l}:{c[3][0]:.4f}/{c[3][1]:.4f}/{c[3][2]:.4f}" for l,c in enumerate(C)))
    def place(self,S):
        for L,b in enumerate(self.model.layers):
            if L<S-1: continue
            k,v,h,_=self.consts[L]
            b.sink=Store(k if L>=S else None,v if L>=S else None,h); install(b)
        # the one-token streams and the teacher stream are advanced by step_train through the hooks
    @torch.no_grad()
    def rule(self,ids):
        x=self.model.embed_tokens(torch.from_numpy(ids).to(self.device)[:,None]); s=self.teacher[:8]; keep=(self.rows,self.log); self.rows,self.log=[],lambda *_:0
        code=[]
        for L,b in enumerate(self.model.layers):
            self.L=L; mods={t:b.get_submodule(p) for t,p in sb.ch.PATHS.items()}
            H=sb.Sandbox._hessian(self,(b.input_layernorm(q[None]) for q in s))
            rec=sb.Sandbox._compress(self,L,{t:mods[t] for t in "kv"},("k","v"),H); z=b.input_layernorm(x)[:,0]; e=[]
            for t in "kv":
                y=mods[t](z); e.append(float(((z@rec[t].to(z.device).T-y).square().sum(1)/y.square().sum(1)).mean()))
            code.append(e); s=self.forward_block(b,s); x=self.block_firsts(b,x)
        self.L=0; self.rows,self.log=keep
        ok=[all(c<e for c,e in zip(self.consts[L][3][:2],code[L])) for L in range(len(code))]
        S=len(ok)
        while S and ok[S-1]: S-=1
        self.log("code error on k0/v0 by block "+" ".join(f"{l}:{a:.3f}/{b:.3f}" for l,(a,b) in enumerate(code)))
        self.code_err=code
        return max(S,1)
    # ---- what no longer sees position 0
    def _hessian(self,chunks):
        cut=self.free() or (self.start_block is not None and self.L==self.start_block-1 and self.after_qkv)
        return super()._hessian((x[:,1:] for x in chunks) if cut else chunks)
    after_qkv=False
    def _solve(self,L,mod,D0):
        a=self.train; keep=a.firsts_weight
        if self.start_block is not None and L>=self.start_block-1: a.firsts_weight=0.0
        try: return super()._solve(L,mod,D0)
        finally: a.firsts_weight=keep
    def _tail(self,L,x):
        h=getattr(self.model.layers[L],"sink",None)
        return super()._tail(L,x if h is None else first(x,h.h))
    def _compress(self,L,mods,stage_types,H):
        r=super()._compress(L,mods,stage_types,H)
        if tuple(stage_types)==sb.STAGES[0]:
            self.after_qkv=True
            if self.free():      # v is now coded in its gauge: the stored value goes there too
                M=torch.from_numpy(np.load(self.out/"gauge"/f"gauge_{L:02d}.npz")["M"]); st=self.model.layers[L].sink
                st.v=torch.einsum("gij,gj->gi",M,st.v.cpu().double().view(len(M),-1)).reshape(-1).float().to(self.device)
        return r
    def _train(self,block,name,weights,scales,steps,order,held,shown):
        if self.free() and self.train_sink and name!="0 float": scales=scales+[block.sink.k_norm.weight,block.sink.v_norm.weight]
        return super()._train(block,name,weights,scales,steps,order,held,shown)
    def step_train(self):
        self.after_qkv=False; L=self.L; r=super().step_train(); st=getattr(self.model.layers[L],"sink",None)
        if st is not None:
            (self.out/"sink").mkdir(exist_ok=True)
            np.savez(self.out/"sink"/f"sink_{L:02d}.npz",**{k:getattr(st,k).cpu().numpy() for k in "kvh" if getattr(st,k) is not None})
        return r
    def metrics(self,block):
        if not self.free(): return super().metrics(block)
        att,cfg=block.self_attn,block.self_attn.config; nh,nk,hd=cfg.num_attention_heads,cfg.num_key_value_heads,att.head_dim
        N,T,m=self.student.shape; rng=torch.Generator().manual_seed(int(fd.rng_for(self.seed,self.L,"cotangent").integers(2**62)))
        A={t:torch.zeros(m,m,dtype=torch.float64) for t in "qkv"}; d={t:0. for t in "qk"}; w,w2=({t:0. for t in "qk"} for _ in range(2))
        O=att.o_proj.weight.detach().cpu().view(m,nh,hd); gram,power=torch.einsum("ahi,ahj->hij",O,O).double(),torch.zeros(nh,dtype=torch.float64)
        amp=gram.diagonal(dim1=1,dim2=2).sum(1).sqrt().float()[:,None,None].to(self.device); out,hs={},[]
        def catch(t):
            def hook(_m,args,o): out[t]=(args[0].detach()[0],o.detach().requires_grad_(True)); return out[t][1]
            return hook
        block(self.student[:1],attention_mask=None,position_embeddings=self.pe)      # sets the lazy hooks before these
        for t in "qk": hs.append(block.get_submodule(sb.ch.PATHS[t]).register_forward_hook(catch(t)))
        mask=torch.ones(T,T,dtype=torch.bool,device=self.device).triu(1)
        for i in range(N):
            rms=self.teacher_out[i].square().mean(-1,keepdim=True).sqrt(); u=torch.randn(T,m,generator=rng).to(self.device)/rms; u[0]=0
            with torch.enable_grad():
                y=block(self.student[i:i+1],attention_mask=None,position_embeddings=self.pe); g=torch.autograd.grad((y[0]*u).sum(),[out[t][1] for t in "qk"])
            for t,gt in zip("qk",g):
                e=gt[0].square(); e[0]=0; s=e.sum(1); A[t]+=((out[t][0]*s[:,None]).T@out[t][0]).cpu(); d[t]=d[t]+e.cpu().double().sum(0).numpy()
                w[t]+=float(s.cpu().double().sum()); w2[t]+=float(s.cpu().double().square().sum())
            x=out["q"][0]; q=att.q_norm(out["q"][1].detach().view(1,T,nh,hd)).transpose(1,2); k=att.k_norm(out["k"][1].detach().view(1,T,nk,hd)).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,*self.pe)
            a=(q[0]@k[0].repeat_interleave(nh//nk,0).transpose(1,2)*att.scaling).masked_fill_(mask,-torch.inf).softmax(-1); a[:,:,0]=0
            z=(a@x).div_(rms); power+=z.square().sum((1,2)).cpu().double(); z=(z*amp).view(-1,m); A["v"]+=(z.T@z).cpu()
        for h in hs: h.remove()
        G=(gram*power[:,None,None]).view(nk,nh//nk,hd,hd).sum(1); note=[]
        for t in "qk":
            d[t],lam=mt.shrink(d[t],w[t],w2[t]); note.append(f"{t} {w[t]**2/w2[t]:.0f} effective tokens, shrinkage {lam:.3f}")
        return {t:mt.sym(M).numpy()/(N*T) for t,M in A.items()},d,mt.sym(G),"position 0 out; "+"; ".join(note)

def load_sink(model,d):
    """Stored constants of a coded run, for global_tune.py and any evaluation."""
    for f in sorted(Path(d).glob("sink_*.npz")):
        z=np.load(f); b=model.layers[int(f.stem.split("_")[1])]; g=lambda k: torch.from_numpy(z[k]).to(sb.device_of(model)) if k in z else None
        b.sink=Store(g("k"),g("v"),g("h")); install(b)

if __name__=="__main__":
    a=sb.parse_args(REST); SinkBox.start_block,SinkBox.train_sink,SinkBox.dose=OWN.sink_start,OWN.sink_train,True
    sb.Sandbox=SinkBox; sb.run(a)
