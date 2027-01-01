"""Perturbation series of E0 on the ORIGINAL model. usage: lr.py q|s [nval ntrain]
delta_{l+1} = f(h+d)-f(h) + eps(h+d).  LL: linear transport, eps(h) frozen (order 1). LH: linear, eps responds linearly (order-1 Dyson sum).
O2: consistent second order. FF: full original transport, eps(h) frozen. FR: everything (= the compressed model, the check).
FL: full transport, eps(h)+eps'(h)d. Singles: 2n directions, order 1, Fisher Gram."""
from lrlib import *
w=sys.argv[1]; nv,nt=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 and sys.argv[2].isdigit() else (3,3)
m=start(w); T=1024; P=pe(m,T); O,A=splices(m,w); n=len(O); X=wins(T,nv,nt); V=m.embed_tokens.weight.data; nw,eps=m.norm.weight.data,m.config.rms_norm_eps
fn=lambda h:rms(h,nw,eps); ORD="ord" in sys.argv; K=["LL","LH","O2","FF","FL","FR"] if ORD else ["LL","LH","FF","FR"]; res={k:[] for k in K}; quad={k:[] for k in K}; rel=[]; G=0; diag=[]; npos=0; sk=[]
def kl(a,h):
    lb=(h@V.T).log_softmax(-1); return float((a.exp()*(a-lb)).sum(-1).mean())
def fq(a,dh):   # 1/2 delta' F delta at the logits, dh = first-order change of the normed state
    z=dh@V.T; p=a.exp(); mu=(p*z).sum(-1,keepdim=True); return .5*float((p*(z-mu).square()).sum(-1).mean())
d2=lambda f,h,a,b:jvp(lambda x:jvp(f,(x,),(b,))[1],(h,),(a,))[1]
for wi,x in enumerate(X):
    h=m.embed_tokens(x[None]); D={k:torch.zeros_like(h) for k in K}; d1=torch.zeros_like(h); dd=torch.zeros_like(h); S=torch.zeros(0,1,T,h.shape[-1]); rr=[]
    for L in range(n):
        o,a=O[L],A[L]
        for g in ("attn","mlp"):
            f=(lambda y:y+o.attn(y,P)) if g=="attn" else (lambda y:y+o.mlp(y)); fh=(lambda y:y+a.attn(y,P)) if g=="attn" else (lambda y:y+a.mlp(y))
            y=f(h); yh=fh(h); e=yh-y
            S=torch.cat([J(f,h,S,True),e[None]]) if len(S) else e[None]
            N={}
            N["LL"]=J(f,h,D["LL"])+e; N["LH"]=J(fh,h,D["LH"])+e
            if ORD:
                dn=J(f,h,dd)+.5*d2(f,h,d1,d1)+J(fh,h,d1)-J(f,h,d1); d1=N["LL"]; dd=dn; N["O2"]=d1+dd
                N["FL"]=f(h+D["FL"])-y+e+J(fh,h,D["FL"])-J(f,h,D["FL"])
            N["FF"]=f(h+D["FF"])-y+e; N["FR"]=fh(h+D["FR"])-y
            D=N; h=y
        for q in list(D.values())+[d1,dd]: q[:,0]=0
        S[:,:,0]=0; hn=h.square().sum(-1)[0,1:]; rr.append([float((D[k][0,1:].square().sum(-1)/hn).mean()) for k in K])
    rel.append(rr); q=slice(1,T-1,4); a=(fn(h)[0,q]@V.T).log_softmax(-1)
    for k in K:
        res[k].append(kl(a,fn(h+D[k])[0,q])); quad[k].append(fq(a,J(fn,h,D[k])[0,q]))
    q=np.arange(5,T-1,16); a=(fn(h)[0,q]@V.T).log_softmax(-1); p=a.exp(); Z=J(fn,h,S,True)[:,0,q]; g=0
    for j in range(len(q)):
        z=Z[:,j]@V.T; z=(z-z@p[j][:,None])*p[j].sqrt(); g=g+z@z.T
    G=G+g.double().numpy()/len(q); NW=wi+1
    sk.append([kl(a,fn(h+s[None][0])[0,q]) for s in S])
    np.savez(f"lr_{w}_part.npz",G=G/NW,res=np.array([res[k] for k in K]),quad=np.array([quad[k] for k in K]),rel=np.array(rel),sk=np.array(sk))
    say(wi,"KL",{k:round(res[k][-1],3) for k in K},"quad",{k:round(quad[k][-1],3) for k in K},"gram joint",round(float(.5*g.sum())/len(q),3),"diag",round(float(.5*g.trace())/len(q),3),"diag KL",round(sum(sk[-1]),3))
G=G/NW
say("MEAN KL",{k:round(np.mean(res[k]),4) for k in K}); say("MEAN quad",{k:round(np.mean(quad[k]),4) for k in K}); say("order-1 singles: half trace",.5*np.trace(G),"half sum",.5*G.sum(),"ratio",G.sum()/np.trace(G),"singles through exact readout",np.sum(np.mean(sk,0)))
np.savez(f"lr_{w}.npz",G=G,res=np.array([res[k] for k in K]),quad=np.array([quad[k] for k in K]),rel=np.array(rel),sk=np.array(sk))
