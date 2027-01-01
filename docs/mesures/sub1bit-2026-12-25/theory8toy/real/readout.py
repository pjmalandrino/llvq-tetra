# readout.py models... : is KL set by (final-state error energy, shrink) alone? For every saved joint, the residual of a MOVED error (donor) is rescaled to the target's residual energy and given the target's shrink and mean shift.
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
HERE=Path(__file__).parent; PLE=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6"); MODELS["p"]=PLE; MODELS["x"]=PLE
_si=sb.split_ids
if "l" in sys.argv[1:]: sb.split_ids=lambda a,b,c,d:_si(a,b,c,HERE/"cache" if "Llama" in a else d)
def head(w):
    m=start(w); return m.lm_head.weight.data if hasattr(m,"lm_head") and m.lm_head is not None else m.embed_tokens.weight.data
def meas(f,g,E,lu):
    k=u=v=q=0.
    for s in chunks(len(f),128):
        lp=(f[s]@E.T).log_softmax(-1); lq=(g[s]@E.T).log_softmax(-1); p=lp.exp(); d=lq-lp; k-=float((p*d).sum()); a=lu-lp; a=a-(p*a).sum(1,keepdim=True); md=(p*d).sum(1,keepdim=True); u+=float((p*a*d).sum()); v+=float((p*a*a).sum()); q+=float((p*(d-md).square()).sum())/2
    return k/len(f),u/v,q/len(f)
def dec(f,g):
    c=f-f.mean(0); z=g-f; m=z.mean(0); z=z-m; a=-float((z*c).sum()/c.square().sum()); return c,m,a,z+a*c,float(c.square().sum())
if __name__=="__main__":
    for w in sys.argv[1:]:
        z=np.load((HERE if w in "pxl" else R/"theory6")/f"joint_{w}.npz"); T=lambda n:torch.from_numpy(z[n]).float(); f=T("f"); E=head(w).float(); lu=unigram(w,len(E)); D={}
        names=[k for k in z.files if "_" in k]
        for n in names: D[n]=dec(f,T(n))
        for n in names:
            c,m,a,r,Wc=D[n]; k,l,q=meas(f,T(n),E,lu); out=[]
            for dn in ("all_moved","mlp_moved"):
                rd=D[dn][3]; g=f+m-a*c+rd*(r.norm()/rd.norm()); out.append(meas(f,g,E,lu))
            rr=torch.randn(r.shape,generator=torch.Generator().manual_seed(0)); L=torch.linalg.cholesky((r.T@r).double()+1e-3*float(r.square().sum())/r.shape[1]*torch.eye(r.shape[1]).double()).float(); rr=rr@L.T; g=f+m-a*c+rr*(r.norm()/rr.norm()); o3=meas(f,g,E,lu)
            print(f"{w} {n:10s} KL {k:.3f} E {float((r-a*c).square().sum())/Wc:.3f} Eres {float(r.square().sum())/Wc:.3f} shrink {a:.3f} lamF {l:.3f} quad {q:.3f} | donor all_moved KL {out[0][0]:.3f} ratio {out[0][0]/k:.2f} lamF {out[0][1]:.3f} quad {out[0][2]:.3f} | donor mlp_moved {out[1][0]/k:.2f} | gaussian of target's own covariance {o3[0]/k:.2f}",flush=True)
