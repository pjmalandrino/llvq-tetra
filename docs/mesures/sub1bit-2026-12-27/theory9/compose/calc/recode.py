"""Attention of every block from 1 on, GPTQ 3 bits (floor.scalar, as synth2's gptq_all.py: Hessians of all positions, original stream, the 32 calibration windows). synth2 deleted its T_gptqa8 files at 23:10, so the attention is coded again here: w/<k>.attn (q k v o, every token counted once) and w/<k>.kv (k and v with position 0 weighted 1024 times). The MLPs are read from T_gptqh8, which are the same files."""
from bench import *; from safetensors.torch import save_file
(HERE/"w").mkdir(exist_ok=True); X=train("q",0,32); m=start("q"); P=pe_(m,T); h=[m.embed_tokens(X[i:i+4]) for i in range(0,32,4)]
cod=lambda b,t,H_,k:torch.from_numpy(np.ascontiguousarray(floor.scalar(b.get_submodule(PATH[t]).weight.data.double().numpy(),H_.double().numpy(),8,f"{k}.{t}",True,False)[0])).float().contiguous()
for L,b in enumerate(m.layers):
    C=[]; hk=b.get_submodule(PATH["o"]).register_forward_pre_hook(lambda _,z:C.append(z[0].reshape(-1,z[0].shape[-1]).T@z[0].reshape(-1,z[0].shape[-1])))
    x=[b.input_layernorm(y) for y in h]; h=[y+b.self_attn(hidden_states=z,attention_mask=None,position_embeddings=P)[0] for y,z in zip(h,x)]; hk.remove()
    if L:
        H1=sum(z.reshape(-1,z.shape[-1]).T@z.reshape(-1,z.shape[-1]) for z in x)/(32*T); H0=sum(z[:,0].T@z[:,0] for z in x)/(32*T); k=2*L
        save_file({t:cod(b,t,sum(C)/(32*T) if t=="o" else H1,k) for t in ATT},str(HERE/f"w/{k:02d}.attn.safetensors")); save_file({t:cod(b,t,H1+1023*H0,k) for t in "kv"},str(HERE/f"w/{k:02d}.kv.safetensors"))
    if L<len(m.layers)-1: h=[y+b.mlp(b.post_attention_layernorm(y)) for y in h]
    say(L)
