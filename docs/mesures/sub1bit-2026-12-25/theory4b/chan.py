"""Fisher Gram of the single final errors, split along a few per-token directions. usage: chan.py q|s"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; sid,rev=(ID,REV) if w=="q" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"); common.ID,common.REV=sid,rev
S=torch.load(f"final_{w}.pt"); V=cy.load_model(sid,rev).embed_tokens.weight.float(); f0=S["f0"]; Np=len(f0); N=S["D1.0"].shape[0]
ids=torch.from_numpy(sb.split_ids(sid,rev,"train",R/"cache")[:2_000_000].astype(np.int64)); un=torch.bincount(ids,minlength=len(V)).float()+.1; un=(un/un.sum()).log()
np.set_printoptions(precision=3,suppress=True,linewidth=200); res={}
JK=[k for k in S if k.startswith("J")]
for t in (.25,1.):
    D=S[f"D{t}"].float(); J=[k for k in JK if k.startswith(f"J{t}")]; G=torch.zeros(N,N,dtype=torch.float64); B=torch.zeros(2,2,dtype=torch.float64); KS=np.zeros(N); KJ=np.zeros(len(J)); QJ=np.zeros(len(J)); A=np.zeros((Np,2,N+len(J))); Vz=np.zeros((Np,2)); GP=torch.zeros(N,N,dtype=torch.float64); QP=np.zeros(len(J)); X=np.zeros((N,len(J)))
    for p in range(0,Np):
        l=f0[p]@V.T; pr=l.softmax(-1); lp=l.log_softmax(-1); E=torch.cat([D[:,p],torch.stack([S[k][p].float() for k in J])]); Z=E@V.T
        k1=(pr*(lp-(l+Z).log_softmax(-1))).sum(1).numpy(); KS+=k1[:N]/Np; KJ+=k1[N:]/Np
        C=(Z-(Z@pr)[:,None])*pr.sqrt(); dirs=torch.stack([l-(l*pr).sum(),un-l]); dirs=dirs-(dirs@pr)[:,None]; dirs=dirs*pr.sqrt()
        for i in (0,1): Vz[p,i]=float(dirs[i].square().sum()); A[p,i]=(C@dirs[i]/dirs[i].square().sum()).numpy()
        g=(C@C.T).double(); G+=g[:N,:N]/Np; QJ+=np.diag(g.numpy())[N:]/Np/2; X+=g[:N,N:].numpy()/Np
        q=torch.linalg.qr(dirs.T)[0]; C2=C-(C@q)@q.T; g=(C2@C2.T).double(); GP+=g[:N,:N]/Np; QP+=np.diag(g.numpy())[N:]/Np/2
    G,GP=G.numpy(),GP.numpy(); res.update({f"G{t}":G,f"GP{t}":GP,f"KS{t}":KS,f"KJ{t}":KJ,f"QJ{t}":QJ,f"QP{t}":QP,f"A{t}":A,f"Vz{t}":Vz,f"J{t}":J,f"X{t}":X})
    I={"all":np.arange(N),"mlp":np.arange(1,N,2),"attn":np.arange(0,N,2)}
    for nm,i in I.items():
        g=G[np.ix_(i,i)]; gp=GP[np.ix_(i,i)]; print(f"t {t} {nm}: S {KS[i].sum()/t**2:.3f} S quad {np.trace(g)/2/t**2:.3f} | linear superposition {g.sum()/2/t**2:.3f} ratio {g.sum()/np.trace(g):.2f} | off the two directions: ratio {gp.sum()/np.trace(gp):.2f}, share of single {np.trace(gp)/np.trace(g):.2f}")
    for k,a,b,c in zip(J,KJ,QJ,QP): print(f"   {k}: KL {a/t**2:.3f} quad {b/t**2:.3f} off dirs {c/t**2:.3f}")
    print("   mean attenuation along z, sum of singles",(A[:,0,:N].mean(0).sum()/t).round(3),"mlp",(A[:,0,1:N:2].mean(0).sum()/t).round(3)," joints",dict(zip(J,(A[:,0,N:].mean(0)/t).round(3))))
    print("   along (unigram - z)",(A[:,1,:N].mean(0).sum()/t).round(3)," joints",(A[:,1,N:].mean(0)/t).round(3)," V",Vz.mean(0))
    np.savez(f"chan_{w}.npz",**res)
