"""Lost Response on three sets of codes, against assembled truths, on 4 price windows. usage: lr.py [n_cal] [n_price]
ISO: the isolated cells used by rl.py L. HAND: the recipe's own codes. REP: ISO with each last matrix (o, down) re-solved in closed form
against the PREDICTED incoming error, clean hidden activations only, ridge .01 of the mean diagonal fixed before any reading. Nothing is assembled to get REP."""
from m2 import *
NC,NP=int(sys.argv[1]),int(sys.argv[2]); D_=1024; RID=.01
X=torch.from_numpy(pr[:NP]); REF=refs(X); install(); I=codes_iso(); H=codes_hand(); CAL=torch.from_numpy(cal[:NC]); FIR=torch.from_numpy(np.random.default_rng([SEED,2]).choice(ids,2048)[:512])[:,None]
KS=("att","qk","vo","mlp"); flat=lambda A:A[:,1:].reshape(-1,A.shape[-1]).double()
def lost(d,A): y=d@A; return torch.cat([torch.zeros_like(y[:,:1]),y[:,1:]],1)
class Grab:
    "input of a projection"
    def __init__(s,m): s.m=m
    def __enter__(s): s.h=s.m.register_forward_pre_hook(lambda _m,a: setattr(s,"z",a[0])); return s
    def __exit__(s,*_): s.h.remove()
def attp(b,h,p): return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=p)[0]
def errs(b,W,h,a,p):
    with Put(b,att_(W)):
        with Grab(b.self_attn.o_proj) as g: a11=attp(b,h,p)
    with Put(b,pick(W,"vo")): a01=attp(b,h,p)
    with Put(b,pick(W,"qk")): a10=attp(b,h,p)
    return dict(att=a11-a,qk=a11-a01,vo=a11-a10),g.z
def errm(b,W,mid,m):
    with Put(b,pick(W,"mlp")):
        with Grab(b.mlp.down_proj) as g: y=mlp(b,mid)
    return y-m,g.z
def solve(G,E): return torch.linalg.solve(G+RID*G.diagonal().mean()*torch.eye(len(G),dtype=G.dtype),E)
@torch.no_grad()
def fit(W,repair):
    "maps, and the repaired codes if asked. Streams kept: clean H and predicted error e, a window at a time"
    W=[dict(w) for w in W]; A={}; S=[[emb(x[None]),None] for x in CAL]; F1=[emb(FIR),None]
    for s in S+[F1]: s[1]=torch.zeros_like(s[0])
    rec=[]
    for L,b in enumerate(org.layers):
        # attention
        for turn in ((0,1) if repair else (1,)):
            G=torch.zeros(D_,D_,dtype=torch.float64); E={k:G.clone() for k in KS[:3]}; Q=[]
            for h,e in S:
                a=attp(b,h,pe); er,z=errs(b,W[L],h,a,pe); g=flat(a); G+=g.T@g
                for k in er: E[k]+=g.T@flat(er[k])
                Q.append((a,er["att"],attp(b,h+e,pe)-a,z if turn==0 else None))
            for k in E: A[L,k]=solve(G,E[k]).float()
            if turn==0:
                Z=torch.zeros(2048,2048,dtype=torch.float64); Y=torch.zeros(2048,D_,dtype=torch.float64); n=0; r0=r1=0.
                for (h,e),(a,er,dG,z) in zip(S,Q):
                    w=flat(h+a).square().sum(1,keepdim=True).rsqrt(); zz=flat(z)*w; rho=flat(e+dG+lost(dG,A[L,"att"])+er)*w; Z+=zz.T@zz; Y+=zz.T@rho; n+=len(zz); r0+=float(rho.square().sum())
                Z/=n; Y/=n; r0/=n
                if L<START-1:
                    h,e=F1; a=attp(b,h,pe1); er,z=errs(b,W[L],h,a,pe1); rho=(e+attp(b,h+e,pe1)-a+er["att"])[:,0].double(); z=z[:,0].double(); q=1/float((h+a).double().square().sum()); Z+=q*z.T@z; Y+=q*z.T@rho
                B=solve(Z,Y); W[L]["o"]=W[L]["o"]-B.T.float(); rec.append((L,"o",r0,float((B*Y).sum())))
        S2=[]
        for (h,e),(a,er,dG,_) in zip(S,Q): S2.append((h+a,e+dG+er+lost(dG,A[L,"att"])))
        h,e=F1; a=attp(b,h,pe1); er,_=errs(b,W[L],h,a,pe1); F2=(h+a,e+attp(b,h+e,pe1)-a+er["att"])
        for turn in ((0,1) if repair else (1,)):
            G=torch.zeros(D_,D_,dtype=torch.float64); E=G.clone(); Q=[]
            for h,e in S2:
                m=mlp(b,h); er,z=errm(b,W[L],h,m); g=flat(m); G+=g.T@g; E+=g.T@flat(er); Q.append((m,er,mlp(b,h+e)-m,z if turn==0 else None))
            A[L,"mlp"]=solve(G,E).float()
            if turn==0:
                Z=torch.zeros(3072,3072,dtype=torch.float64); Y=torch.zeros(3072,D_,dtype=torch.float64); n=0; r0=0.
                for (h,e),(m,er,dG,z) in zip(S2,Q):
                    w=flat(h+m).square().sum(1,keepdim=True).rsqrt(); zz=flat(z)*w; rho=flat(e+dG+lost(dG,A[L,"mlp"])+er)*w; Z+=zz.T@zz; Y+=zz.T@rho; n+=len(zz); r0+=float(rho.square().sum())
                Z/=n; Y/=n; r0/=n
                if L<START-1:
                    h,e=F2; m=mlp(b,h); er,z=errm(b,W[L],h,m); rho=(e+mlp(b,h+e)-m+er)[:,0].double(); z=z[:,0].double(); q=1/float((h+m).double().square().sum()); Z+=q*z.T@z; Y+=q*z.T@rho
                B=solve(Z,Y); W[L]["down"]=W[L]["down"]-B.T.float(); rec.append((L,"down",r0,float((B*Y).sum())))
        nS=[]
        for (h,e),(m,er,dG,_) in zip(S2,Q):
            c=st(b,h+m); nS.append((c,st(b,h+m+e+dG+er+lost(dG,A[L,"mlp"]))-c))
        h,e=F2; m=mlp(b,h); er,_=errm(b,W[L],h,m); c=st(b,h+m); F1=(c,st(b,h+m+e+mlp(b,h+e)-m+er)-c); S=nS
    return A,W,rec
def drift(x,H): return float(((x-H)[0,1:].square().sum(1)/H[0,1:].square().sum(1)).mean())
def predict(W,A,i):
    "rl.py L on one window: KL, L[28,3], predicted stream entering each block"
    h0=emb(X[i:i+1]).detach(); H=h0; ys,De,tr=[],[],[]
    with torch.enable_grad():
        h=H.clone().requires_grad_(True)
        for L,b in enumerate(org.layers):
            tr.append(h.detach())
            with torch.no_grad(): a=att(b,H); E,_=errs(b,W[L],H,a,pe); mid0=H+a; m=mlp(b,mid0); em,_=errm(b,W[L],mid0,m); H2=st(b,mid0+m)
            dG=att(b,h)-a; y=a+dG+E["att"]+lost(dG,A[L,"att"]); mid=h+y; d0=dG.detach(); De+=[E[k]+lost(d0,A[L,k]) for k in ("qk","vo")]
            dM=mlp(b,mid)-m; z=m+dM+em+lost(dM,A[L,"mlp"]); De.append(em+lost(dM.detach(),A[L,"mlp"])); h=st(b,mid+z); ys+=[y,z]; H=H2
        f=org.norm(h)[0]
    k,g=gt.kl_grad(f.detach()[:-1],REF[i,:-1],head,True); g=torch.cat([g,torch.zeros_like(g[:1])]); GG=torch.autograd.grad(f,ys,g)
    return k,np.array([[float((GG[2*L+(q==2)]*De[3*L+q]).sum(-1).double().sum()) for q in range(3)] for L in range(NB)]),tr
def real(W,i,grad=True):
    "rl.py R on one window for the assembled codes W"
    tr,ys,ins=[],[],[]
    with torch.enable_grad():
        h=emb(X[i:i+1]).detach().requires_grad_(True)
        for L,b in enumerate(org.layers):
            tr.append(h.detach())
            with Put(b,W[L]): a=att(b,h); mid=h+a; m=mlp(b,mid)
            ins+=[h.detach(),mid.detach()]; ys+=[a,m]; h=st(b,mid+m)
        f=org.norm(h)[0]
    k,g=gt.kl_grad(f.detach()[:-1],REF[i,:-1],head,True); g=torch.cat([g,torch.zeros_like(g[:1])]); GG=torch.autograd.grad(f,ys,g); R=np.zeros((NB,3))
    with torch.no_grad():
        for L,b in enumerate(org.layers):
            for q,gr in enumerate(KINDS):
                s=2*L+(q==2); w=dict(W[L]); w.update(pick(ORIG[L],gr))
                with Put(b,w): o=(mlp if q==2 else att)(b,ins[s])
                R[L,q]=float((GG[s]*(ys[s].detach()-o)).sum(-1).double().sum())
    return k,R,tr
if __name__=="__main__":
    out={}; RS=np.load(P/"R.npz"); LS=np.load(P/"L.npz")
    A={}; A["ISO"],_,_=fit(I,False); say("maps ISO"); A["HAND"],_,_=fit(H,False); say("maps HAND"); A["REP"],REPW,rec=fit(I,True); say("maps REP"); out["rec"]=np.array([(L,t=="down",a,b) for L,t,a,b in rec]); W={"ISO":I,"HAND":H,"REP":REPW}
    clean=[]
    with torch.no_grad():
        for i in range(NP):
            h=emb(X[i:i+1]); c=[]
            for b in org.layers: c.append(h); h=b(h,attention_mask=None,position_embeddings=pe)
            clean.append(c)
    for n in W:
        for what,f in (("LR",lambda i:predict(W[n],A[n],i)),("REAL",lambda i:real(W[n],i))):
            K,V,dr=[],[],[]
            for i in range(NP): k,v,tr=f(i); K.append(k); V.append(v); dr.append([drift(x,c) for x,c in zip(tr[1:],clean[i][1:])])
            out[f"{n}_{what}_K"],out[f"{n}_{what}_V"],out[f"{n}_{what}_dr"]=np.array(K),np.stack(V,-1),np.array(dr); say(n,what,"KL",np.round(K,4),"mean %.4f"%np.mean(K),"sum",round(float(np.mean(V,0).sum()),4)); np.savez(OUTD/f"lr_{NC}_{NP}.npz",**out)
    say("saved KH",RS["KH"][:NP],"saved KP",LS["KP"][:NP]); torch.save([{k:w[k] for k in ("o","down")} for w in REPW],os.environ.get("TMPDIR","/tmp")+"/m2_rep.pt")
