"""FA: see PREDICT-FA.md. usage: fa.py q kinds"""
import sys; from bench4 import *; import carto_any as cy; frozen("PREDICT-FA.md")
exec((SY/"pred.py").read_text().split("def measure")[1].join(["def measure",""]).split("def fit3m")[0]); setnet("T"); TRI=torch.ones(T,T,dtype=torch.bool,device=DEV).triu(1)
def split(M,k,x):
    B=M.layers[k//2]; A=B.self_attn; return A,B.input_layernorm(x)
def patt(M,k,x):
    A,x=split(M,k,x); n=len(x); q=A.q_norm(A.q_proj(x).view(n,T,-1,A.head_dim)).transpose(1,2); ky=A.k_norm(A.k_proj(x).view(n,T,-1,A.head_dim)).transpose(1,2); q,ky=cy.rotate(q,ky,*b.P); return (q@ky.repeat_interleave(q.shape[1]//ky.shape[1],1).transpose(2,3)*A.scaling).masked_fill(TRI,-torch.inf).softmax(-1)
def val_(M,k,p,x):
    A,x=split(M,k,x); n=len(x); v=A.v_proj(x).view(n,T,-1,A.head_dim).transpose(1,2); return A.o_proj((p@v.repeat_interleave(p.shape[1]//v.shape[1],1)).transpose(1,2).reshape(n,T,-1))
def path(M,k,hp,hv): return torch.cat([val_(M,k,patt(M,k,hp[i:i+4]),hv[i:i+4]) for i in range(0,len(hp),4)])
for kind in sys.argv[2].split(","):
    P=torch.load(FD/f"v3_T_{kind}.pt",map_location=DEV); setkind(kind); h=b.org.embed_tokens(X); d=torch.zeros_like(h); g3=torch.Generator(device=DEV).manual_seed(31); rows,bins=[],[]; chk=0.; PP=[]
    for k in range(N):
        g=bat(lambda x:b.raw(b.org,k,x),h); G=bat(lambda x:b.raw(b.org,k,x),h+d)-g
        if b.amp[k]==0: d=z0(d+G); h=h+g; continue
        o=P[k]; e0=coder(k)(h)-g
        if k%2==0 and float(b.amp[k])==1:
            p=dict(Q=o["Q"],b=o["b"]); q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; ep0=flat(eps/q); xx=ep0.square().sum(-1); g2=flat(g).square().sum(-1); chk=max(chk,float((path(b.m,k,h+d,h+d)-coder(k)(h+d)).norm()/G.norm()))
            s2=lambda y:sum(float(patt(b.org,k,y[i:i+4])[:,:,1:,1:].square().double().cpu().sum()) if False else float(patt(b.org,k,y[i:i+4])[:,:,1:,1:].square().sum()) for i in range(0,len(y),4)); PP.append([k,s2(h+d)/s2(h)])
            for m,(f_) in enumerate((lambda M,y:path(M,k,y,y),lambda M,y:path(M,k,h,y),lambda M,y:path(M,k,y,h))): measure(k,h,g,e0,eps,p,lambda y:f_(b.m,y),lambda y:f_(b.org,y),d,q,ep0,xx,g2,m,1.,rows,bins)
        y=d+(G if o["Qp"] is None else G-G@o["Qp"].T)+e0
        if o["Qp"] is not None: y=y+mem(o,e0+g@o["Q"].T-o["b"]*h.norm(dim=-1,keepdim=True),G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
        d=z0(y); h=h+g
    R=np.array(rows); np.save(SY/f"d/fa_{kind}.npy",R); say("FA",kind,"path against the model (max relative to G)",f"{chk:.1e}")
    c,r=R[:,5],np.sqrt(R[:,8]); rho=c/r
    for nm,lo,hi in (("all",0,28),("blocks 1-9",1,10),("blocks 10-18",10,19),("blocks 19-27",19,28)): say("FA",kind,nm,{mm:dict(r=round(float(np.median(r[s])),3),rho=round(float(np.median(rho[s])),3),c=round(float(np.median(c[s])),3),a=round(float(np.median(R[s,3])),3)) for i,mm in enumerate(("a as now","b pattern frozen","c value frozen")) for s in [(R[:,1]==i)&(R[:,0]//2>=lo)&(R[:,0]//2<hi)]})
    ra,rb=r[R[:,1]==0],r[R[:,1]==1]; say("FA",kind,"r lower under b on",int((rb<ra).sum()),"of",len(ra),"groups; median paired difference b-a",round(float(np.median(rb-ra)),3))
    PP=np.array(PP); np.save(SY/f"d/faP_{kind}.npy",PP); rk=lambda v:np.argsort(np.argsort(v)); D=np.log(R[R[:,1]==0][:,8])-np.log(R[R[:,1]==1][:,8]); L=np.log(PP[:,1]); assert (PP[:,0]==R[R[:,1]==0][:,0]).all()
    say("FA",kind,"P = sum A'^2 / sum A^2 over sources s>0 (original's pattern): median",round(float(np.median(PP[:,1])),3),"| Spearman of ln r2 free - ln r2 frozen with ln P",round(float(np.corrcoef(rk(D),rk(L))[0,1]),3),"| median ln r2 free",round(float(np.median(np.log(R[R[:,1]==0][:,8]))),3),"frozen",round(float(np.median(np.log(R[R[:,1]==1][:,8]))),3),"| r2 frozen under free on",int((D>0).sum()),"of",len(D),"| c frozen over free on",int((R[R[:,1]==1][:,5]>R[R[:,1]==0][:,5]).sum()))
