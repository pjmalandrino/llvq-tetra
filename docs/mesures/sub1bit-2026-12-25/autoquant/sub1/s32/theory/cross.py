"""Crossed networks: h' = fix[h + F(h) + t (s e + r DE(h))], e the clean error, DE its change on the stream it reads. s: sign of the frozen part, r: sign of the moving part, 0 = fixed sources. HYPOTHESES-3.md
usage (CPU, load-gated between networks): cross.py half | hand <n_windows>. half: .5 b/w container, N/lot.json. hand: .970 container, V/lot2.json"""
import os,sys,time
if __name__=="__main__": os.environ.update(DEV="cpu",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",VECLIB_MAXIMUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
sys.dont_write_bytecode=True; import numpy as np,torch; from pathlib import Path
D2=Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2"); HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(D2/"W"),str(D2/"S")]; t0=time.time()
say=lambda *a:print(f"[{time.time()-t0:5.0f}]",*a,flush=True)
def calm():
    while os.getloadavg()[0]>7: time.sleep(15)
def load(which):
    "-> L, windows, setup(x) -> c, net, e, F*. net.raw(0, ..) original, net.raw(1, ..) coded"
    torch.set_grad_enabled(False); import second as sc,structure as st
    if which=="hand": L=sc.load(); P=sc.PARTS=sc.read_container(); sc.attach(P); X=sc.lot2_windows()
    else: L=st.load(); X=L.lot16()
    from structure import gain
    def setup(x): c,net,src,oH=gain.setup(torch.from_numpy(x[None]).to(L.DEV)); net.M=(L.org,L.cod); return c,net,src,oH
    return L,X,setup
def run(net,H,Fs,e,t,s,r,j=1,ref=None,see=None):
    "ref: the source whose change is DE (default e)"
    ref=e if ref is None else ref; h=H[1]
    for k in range(1,net.N):
        o=net.raw(0,k,h); E=s*e[k]
        if r: E=E+r*((net.raw(j,k,h)-o)-ref[k])
        if see: see(k,h,o)
        h=net.fix(h+o+t*E,k)
    return h
def kl(net,c,h): from_=__import__("fixed"); return from_.metrics(net,c,h)[0]
def hid(h,H): return float(((h-H)[0,1:].norm(dim=-1)/H[0,1:].norm(dim=-1)).median())
def split(src,Fs):
    "e along F* and orthogonal to it, token by token, each at the norm of e"
    a,b={},{}; f=lambda u,n:u*(n/u.norm(dim=-1,keepdim=True).clamp_min(1e-9))
    for k in src: e=src[k]; F=Fs[k]; n=e.norm(dim=-1,keepdim=True); p=(e*F).sum(-1,keepdim=True)/(F*F).sum(-1,keepdim=True)*F; a[k]=f(p,n); b[k]=f(e-p,n)
    return a,b
def main(which,nw):
    L,X,setup=load(which); torch.set_num_threads(2); out={}; PAR=np.zeros((nw,2,56,8)); say(which,"loaded",L.DEV)
    for w in range(nw):
        calm(); c,net,e,Fs=setup(X[w]); H=c["H"]; todo=[(f"t{t:g} s{s:+d} r{r:+d}",e,t,s,r) for t in ((.5,) if which=="half" else (.5,1.)) for s,r in ((1,1),(1,0),(-1,0),(-1,-1),(1,-1),(-1,1))]
        if which=="half": a,b=split(e,Fs); todo+=[(f"{n} s{s:+d}",q,.5,s,0) for n,q in (("along F*",a),("orthogonal",b)) for s in (1,-1)]
        keep={}
        for n,q,t,s,r in todo:
            calm(); par=(t==.5 and r==0 and q is e); road={}
            h=run(net,H,Fs,q,t,s,r,see=(lambda k,x,o: road.__setitem__(k,((x-H[k])[0,1:].clone(),(o-Fs[k])[0,1:].clone()))) if par else None); v=kl(net,c,h); out.setdefault(n,[]).append(v); out.setdefault(n+" hidden",[]).append(hid(h,H[net.N])); say("window",w,n,f"KL {v.mean():.4f} hidden {out[n+' hidden'][-1]:.3f}")
            if par: keep[s]=road
        for k in range(1,net.N):                                     # parity of the two fixed roads; weight 0 raw, 1 by 1/|h*|^2
            (dp,Dp),(dm,Dm)=keep[1][k],keep[-1][k]; ek=.5*e[k][0,1:]; f=Fs[k][0,1:]; S=(Dp+Dm)/2
            for u in (0,1): g=(1/H[k][0,1:].double().pow(2).sum(-1,keepdim=True)) if u else 1.; i=lambda x,y:float((x.double()*y.double()*g).sum()); PAR[w,u,k]=[i(dp,dm),i(dp,dp),i(dm,dm),i(S,f),i(f,f),i(S,ek),i((Dp-Dm)/2,ek),i(dp+dm,ek)/2]
        np.savez(HERE/f"cross_{which}.npz",parity=PAR[:w+1],**{k.replace("*","star"):np.array(v) for k,v in out.items()}); del c,net,e,Fs,H,keep
    M={k:np.mean(v) for k,v in out.items()}; print("means over",nw,"windows"); [print(f"  {k:18s} {v:.4f}") for k,v in M.items() if "hidden" not in k]
    for t in sorted({n.split()[0] for n in M if n[0]=="t"}):
        g=lambda s,r:np.log(M[f"{t} s{s:+d} r{r:+d}"]); O=(g(1,0)-g(-1,0))/2; R=((g(1,1)-g(1,-1))+(g(-1,1)-g(-1,-1)))/4; print(f"{t}: fixed/live + {np.exp(g(1,0)-g(1,1)):.3f} - {np.exp(g(-1,0)-g(-1,-1)):.3f} | O (r = 0) {O:+.3f}, O over the four r!=0 {((g(1,1)+g(1,-1))-(g(-1,1)+g(-1,-1)))/4:+.3f} | R {R:+.3f}, R at s + {(g(1,1)-g(1,-1))/2:+.3f}, at s - {(g(-1,1)-g(-1,-1))/2:+.3f} | live odd part {(g(1,1)-g(-1,-1))/2:+.3f}")
    if which=="half": print("half log ratio fixed(+)/fixed(-):",{n:round(float(np.log(M[n+' s+1']/M[n+' s-1'])/2),3) for n in ("along F*","orthogonal")})
    for u in (0,1):
        for nm,s in (("att",slice(2,56,2)),("mlp",slice(3,56,2))): p=PAR[:,u].sum(0)[s]; print(f"parity weight {u} {nm}: cos(d+, d-) {p[:,0].sum()/np.sqrt(p[:,1].sum()*p[:,2].sum()):+.3f}; <S,F*> < 0 in {(p[:,3]<0).sum()}/{len(p)}, pooled {p[:,3].sum()/p[:,4].sum():+.3f} of |F*|2; <S,e> {p[:,5].sum():.3g} against <odd part,e> {p[:,6].sum():.3g}; <even part of d,e> {p[:,7].sum():.3g}")
if __name__=="__main__": main(sys.argv[1],int(sys.argv[2]))
