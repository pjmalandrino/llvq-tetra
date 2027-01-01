"""Equal clean error energy, two kinds of error: the real coder against white noise on the original's weights (one level a group). Solo losses, joint loss, fixed sources, and the crossed networks of ../cross.py. PREDICTIONS.md
usage (GPU, by launch_duel.sh): duel.py half | hand.  CPU plumbing check, no value printed: duel.py smoke-half | smoke-hand
Saves after every window, so a stop on the time cap leaves the windows done."""
import os,sys,time,types,copy
mode=sys.argv[1]; SM=mode.startswith("smoke"); which=mode.split("-")[-1]; os.environ["HF_HUB_OFFLINE"]="1"; os.environ["DEV"]="cpu" if SM else "mps"; nt="2" if SM else "4"
for v in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]=nt
sys.dont_write_bytecode=True; import numpy as np,torch; from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent)); from cross import load,run,kl,D2,say
L,X,setup=load(which); torch.set_num_threads(int(nt)); OUT=HERE/f"duel_{which}.npz"; assert SM or not OUT.exists()
if SM: import derived as dv; X=dv.gate_windows()[0].cpu().numpy()[:1]
REF=(np.load(D2/"L/solo.npz")["L1"],np.load(D2/"L/solo.npz")["Ls"]) if which=="half" else (np.load(D2/"W/second.npz")["kl"][:,0,0].mean(-1),np.load(D2/"W/second.npz")["solo"].mean(-1))
NZ=types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)); MAT=("qkvo",("gate","up","down")); SIG=np.zeros(56); EN=np.zeros(56)
def level(k,a):
    for t in MAT[k%2]:
        w=L.org.layers[k//2].get_submodule(L.PATHS[t]).weight.data; g=torch.Generator().manual_seed(1000*k+ord(t[0])); NZ.layers[k//2].get_submodule(L.PATHS[t]).weight.data=w+a*w.pow(2).mean().sqrt()*torch.randn(w.shape,generator=g).to(w)
en=lambda x:float(x[0,1:].cpu().double().pow(2).sum())
def calibrate(net,H,e,Fs):
    for k in range(1,net.N):
        a=.3; goal=en(e[k])
        for it in range(8):
            level(k,a); r=goal/en(net.raw(2,k,H[k])-Fs[k])
            if abs(r-1)<.02: break
            a*=r**.5
        assert .9<r<1.1,("noise level",k); SIG[k]=a; EN[k]=r
def solo(net,c,H,k): h=net.fix(H[k]+net.raw(2,k,H[k]),k); [h:=net.fix(h+net.raw(0,j,h),j) for j in range(k+1,net.N)]; return kl(net,c,h).mean()
S=[]; J={}; t0=time.time()
for w in range(len(X)):
    c,net,e,Fs=setup(X[w]); H=c["H"]; net.M=(L.org,L.cod,NZ)
    if w==0: calibrate(net,H,e,Fs); say("noise levels set, energy ratios within",round(float(np.abs(EN[1:]-1).max()),3))
    en_={k:net.raw(2,k,H[k])-Fs[k] for k in e}; v={}
    for nm,src,j in (("coder",e,1),("noise",en_,2)):
        v[nm+" live"]=kl(net,c,run(net,H,Fs,src,1.,1,1,j)); v[nm+" fixed"]=kl(net,c,run(net,H,Fs,src,1.,1,0,j)); v[nm+" none"]=kl(net,c,H[net.N]+sum(net.zero(x) for x in src.values()))
        for s,r in ((1,1),(1,0),(1,-1),(-1,1),(-1,0),(-1,-1)): v[f"{nm} half s{s:+d} r{r:+d}"]=kl(net,c,run(net,H,Fs,src,.5,s,r,j))
    if not SM and not abs(v["coder live"].mean()-REF[0][w])<1e-4: raise SystemExit(f"window {w}: the coder's joint loss is not the stored one. Stop")
    S.append([0.]+[solo(net,c,H,k) for k in (range(1,net.N) if not SM else (1,30,55))]); [J.setdefault(k,[]).append(x) for k,x in v.items()]
    if SM: say("smoke ok, all finite",all(np.isfinite(x).all() for x in v.values()) and np.isfinite(S[0]).all(),"networks",len(v)); sys.exit()
    np.savez(OUT,solo_noise=np.array(S),solo_coder=REF[1][:w+1],sig=SIG,energy=EN,**{k:np.array(x) for k,x in J.items()}); say("window",w,f"done, {time.time()-t0:.0f} s"); del c,net,e,Fs,H,en_,v
    L.empty()
say("DONE",which)
