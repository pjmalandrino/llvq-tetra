"""seq3.py w c half: seq with only the top-energy half of the columns free : the closed-form `down` refit block after block on the COMPRESSED stream (what the recipe's --ls-down does), on top of the map's splices.
target of block L: original block output minus the compressed stream after its attention; ridge 0.1 of the mean diagonal pulled to the original down; then coded like the map.
No dose, no metric change, 32 train windows. Writes w/<w>/seq_<c>/<LL>.mlp.safetensors (gate, up, down)"""
from lib7 import *
from safetensors.torch import save_file
import carto as ca, shutil
fd=ca.fd; mt=ca.mt
w,c,mode=sys.argv[1:4]  # seq = inherited error in the stream; own = every block fed the original stream (a single splice, refit with the recipe's ridge)
assert mode in('seq','half'); a=ca.parse_args(["--model",M[w][0],"--revision",M[w][1],"--device","mps","--threads","4"]); O=H/"w"/w/f"{mode}_{c}"; O.mkdir(exist_ok=True)
tmp=O/f"tmp_{os.getpid()}"; sb.pin_matquant(tmp); m=cy.load_model(*M[w]).to(DEV).eval(); T=2048
cal=sb.grid(sb.split_ids(*M[w],"train",R/"cache"),T); X=cal[np.random.default_rng(0).permutation(len(cal))[:32]]
pe=m.rotary_emb(torch.zeros(1,1,m.config.hidden_size,device=DEV),torch.arange(T,device=DEV)[None])
S=[m.embed_tokens(torch.from_numpy(np.asarray(x)).to(DEV).long()[None]) for x in X]; C=[x.clone() for x in S]
try:
  for L,b in enumerate(m.layers):
    Y=[b(h,attention_mask=None,position_embeddings=pe) for h in S]; W0={t:b.get_submodule(ch.PATHS[t]).weight.data for t in ch.PATHS}
    at=load_file(str(H/"w"/w/f"{L:02d}.attn.product.safetensors")); ml_=load_file(str(H/"w"/w/f"{L:02d}.mlp.{c}.safetensors"))
    for t,x in ({**at,**ml_} if mode in('seq','half') else ml_).items(): b.get_submodule(ch.PATHS[t]).weight.data=x.to(DEV)
    A=B=0; Dn=W0["down"]; Z=[]; e0=e1=e2=0.; mids=[]
    for h,y in zip(C,Y):
        mid=h+b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=pe)[0]; x=b.post_attention_layernorm(mid)[0]
        z=b.mlp.act_fn(b.mlp.gate_proj(x))*b.mlp.up_proj(x); s=y[0].square().sum(-1,keepdim=True).rsqrt(); zz=z[1:]*s[1:]; tg=(y-mid)[0][1:]*s[1:]
        A=A+zz.T@zz/len(zz); B=B+(tg-zz@Dn.T).T@zz/len(zz); mids.append(mid); e0+=float((tg-zz@ml_["down"].to(DEV).T).square().sum(-1).mean())
    A=mt.sym(A.cpu().double()/len(C)).numpy(); B=B.cpu().double().numpy()/len(C); d0=Dn.cpu().double().numpy()
    I=np.flatnonzero(np.abs(ml_["down"].numpy()).sum(0)>0) if c=="neurons" else np.arange(d0.shape[1])
    if mode=='half':
        d1=ml_['down'].double().numpy(); en=np.diag(A)*np.square(d0).sum(0); I=np.sort(np.argsort(-en)[:1488*d0.shape[1]//3072]); r=B+d0@A-d1@A; r=r[:,I]; d0=d1
    # as the map: kept inputs only; the pull is towards the original down
    lam=.1*np.trace(A[np.ix_(I,I)])/len(I); full=B if c!="neurons" else B   # B = (target - W0 z) z'
    if mode!='half': r=B[:,I]+ (d0@A)[:,I]-d0[:,I]@A[np.ix_(I,I)]          # residual with only the kept inputs in place
    D=np.zeros_like(d0) if mode!='half' else d1.copy(); D[:,I]=d0[:,I]+np.linalg.solve(A[np.ix_(I,I)]+lam*np.eye(len(I)),r.T).T
    cod=ca.Coder(a,tmp,L); got,_=(cod.neurons({"down":D},A,True,0,I) if c=="neurons" else cod.product({"down":D},A,True))
    q=torch.from_numpy(np.ascontiguousarray(got["down"],dtype=np.float32)).to(DEV); b.mlp.down_proj.weight.data=q
    N=[]
    for h,y,mid in zip(C,Y,mids):
        n=mid+b.mlp(b.post_attention_layernorm(mid)); n[:,0]=y[:,0]; N.append(n); s=y[0].square().sum(-1).reciprocal(); e2+=float((((n-y)[0].square().sum(-1))*s)[1:].mean()); e1+=float((((h-y)[0]*0).sum()))
    save_file({"gate":ml_["gate"],"up":ml_["up"],"down":q.cpu().contiguous()},str(O/f"{L:02d}.mlp.safetensors"))
    say(L,"block error over stream: map's down",round(e0/32,4),"refit",round(e2/32,4)); 
    for t,x in W0.items(): b.get_submodule(ch.PATHS[t]).weight.data=x
    S,C=Y,(N if mode in('seq','half') else [y.clone() for y in Y])
finally: shutil.rmtree(tmp,ignore_errors=True)
