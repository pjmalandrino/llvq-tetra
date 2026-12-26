"""refitted arms: down re-solved by least squares on the ORIGINAL stream (24 train windows of 1,024, relative weight, ridge 1e-2 of the mean diagonal), after a random half is deleted (rdelr) or after noise 0.5 on up and gate (gausr). usage: rf.py q|p"""
from blib import *
w=sys.argv[1]; b=Bench(w); D=O/f"w_{w}"; D.mkdir(exist_ok=True); cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); X=torch.stack([torch.from_numpy(x[:T].copy()) for x in cal[np.random.default_rng(3).permutation(len(cal))[:24]]]).to(DEV); from safetensors.torch import save_file
h=b.org.embed_tokens(X.long())
for l in range(b.n):
    h=torch.cat([h[i:i+8]+b.raw(b.org,2*l,h[i:i+8]) for i in range(0,24,8)]); blk=b.org.layers[l]; u=blk.post_attention_layernorm(h); y=torch.cat([blk.mlp(u[i:i+8]) for i in range(0,24,8)]); q=(h+y).norm(dim=-1,keepdim=True).reciprocal()
    for kind,src in (("rdelr","rdel"),("gausr","gaus5")):
        b.load([2*l+1],src); mm=b.m.layers[l].mlp; I=(mm.down_proj.weight.data.abs().sum(0)>0).cpu(); A=0; B=0
        for i in range(24): z=((mm.act_fn(mm.gate_proj(u[i]))*mm.up_proj(u[i]))*q[i])[1:]; A=A+z.T@z; B=B+((y[i]*q[i])[1:]).T@z
        A,B=A.cpu().double()[I][:,I],B.cpu().double()[:,I]; S=torch.linalg.solve(A+1e-2*A.diagonal().mean()*torch.eye(len(A),dtype=torch.float64),B.T).T; dn=torch.zeros(mm.down_proj.weight.shape); dn[:,I]=S.float()
        save_file({"up":mm.up_proj.weight.data.cpu().contiguous(),"gate":mm.gate_proj.weight.data.cpu().contiguous(),"down":dn.contiguous()},str(D/f"{l:02d}.{kind}.safetensors"))
    h=h+y
    if l%7==0: say(l)
