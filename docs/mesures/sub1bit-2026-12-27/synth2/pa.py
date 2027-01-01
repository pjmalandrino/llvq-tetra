"""PA: is the residual of a coded group on the damaged stream PASSIVE (another draw) or ACTIVE (oriented against the errors that arrive)?
At group k with inherited error d: e(h+d) = explained + eps', explained = -Q g + b|h| - Q'G (Q' of v3's fit, frozen), eps' the rest (as memcheck.py). eps' = al eps + w, al = <eps',eps>/|eps|^2 position by position, w the FRESH part, orthogonal to eps.
(b) INTERVENTION, every coded group at once, paired by window: d~ = d of another position (roll) or of another window (same position), brought to the norm of d at each position; eps'~ and w~ read from the same coded group on the same h at h + d~.
  raw: eps' replaced by eps'~.   match: w replaced by w~ brought to |w|: same energy and same memory of eps at every position, only the direction of the fresh part differs. THE test.   gauss: w replaced by a Gaussian of the group's shape S, orthogonal to eps, norm |w|.
  roll 0 must give the assembly back (sanity).
(a) SLOPE, one group at a time: m = gradient of the KL at the state after group k, in the assembly from which eps'_k alone has been taken out (so it holds the OTHER errors only; later coded groups answer). cross(x) = <m, x>. Read for eps', w, eps (original), and the floor: eps' rolled across positions (8 draws). all in nat, summed over groups, with the standard error over windows.
usage: pa.py q net kind [draws]"""
import sys; from bench2 import *
frozen("PREDICT-PA.md"); net,kind=sys.argv[2:4]; ND=int(sys.argv[4]) if len(sys.argv)>4 else 4
setnet(net); setkind(kind); P=torch.load(FD/f"v3_{net}_{kind}.pt",map_location=DEV); law.gen.manual_seed(17); nt=len(b.ix)
def klw(h):
    g=b.fin(h); o=[]
    for c,lp in zip(chunks(len(g),128),b.lp): lp=lp.float(); o.append((lp.exp()*(lp-(g[c]@b.E.T).log_softmax(-1))).sum(-1))
    return torch.cat(o).reshape(NW,nt).mean(1).cpu().double().numpy()
def parts(k,d):
    H=b.H[k]; g=b.H[k+1]-H; G=b.raw(b.org,k,H+d)-g; o=P[k]; ex=-(g@o["Q"].T)+o["b"]*H.norm(dim=-1,keepdim=True); eps=fr(k)-ex
    if o["Qp"] is not None: ex=ex-G@o["Qp"].T
    return G,ex,eps,fr(k)+ans(k,d)-ex
def dot(x,y): return (x*y).sum(-1,keepdim=True)
def orth(x,e): return x-dot(x,e)/dot(e,e).clamp_min(1e-20)*e
def scale(x,to): return x*(to.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True).clamp_min(1e-12))
def mis(d,how,s):
    y=d.clone(); 
    if how=="roll": y[:,1:]=torch.roll(d[:,1:],s,1)
    else: y=torch.roll(d,s,0)
    return z0(scale(y,d))
def run(mode=None,how="roll",s=0):
    d=torch.zeros_like(b.H[0]); st=[]; al_=[]
    for k in range(N):
        if b.amp[k]==0: d=z0(d+b.raw(b.org,k,b.H[k]+d)-(b.H[k+1]-b.H[k])); continue
        G,ex,eps,e1=parts(k,d)
        if mode and float(d.square().sum())>0:
            w_=orth(e1,eps)
            if mode=="gauss": e1=e1-w_+scale(orth(rnd(G.shape)@P[k]["L"].T,eps),w_)
            else:
                e2=parts(k,mis(d,how,s))[3]; f=lambda x,y:float(dot(x,y)[:,1:].sum()); al_.append((f(e1,eps)/f(eps,eps),f(e2,eps)/f(eps,eps),f(e1,e1)/f(eps,eps),f(e2,e2)/f(eps,eps),f(w_,orth(e2,eps))/(f(w_,w_)*f(orth(e2,eps),orth(e2,eps)))**.5)); e1=e2 if mode=="raw" else e1-w_+scale(orth(e2,eps),w_)
        d=z0(d+G+ex+e1)
    if al_: say("   memory true, mismatched; energy true, mismatched; cosine of the fresh parts (medians)",np.median(np.array(al_),0).round(3).tolist())
    return klw(b.H[N]+d)
K=run(); K0_=b.kl(b.H[N]+stream()[0][N]); say(net,kind,"assembly",round(K.mean(),4),"control stream()",round(K0_,4),"sanity roll 0",round(run("match","roll",0).mean(),4)); OUT={"K":K}
se=lambda x:float(np.std(x,ddof=1)/len(x)**.5)
def show(nm,L): L=np.array(L); D=L-K; m=D.mean(0); say("INTERV",net,kind,nm,"draws",(L.mean(1)/K.mean()).round(4).tolist(),"| change in % of the assembly",round(100*m.mean()/K.mean(),2),"se windows",round(100*se(m)/K.mean(),2),"sd draws",round(100*D.mean(1).std(ddof=1)/K.mean(),2)); OUT[nm]=L
rs=[137,401,593,811][:ND]
for nm,how,sh in (("match_roll","roll",rs),("match_window","win",[1,3,5,6][:ND]),("raw_roll","roll",rs),("raw_window","win",[1,3,5,6][:ND])): show(nm,[run(nm.split("_")[0],how,s) for s in sh]); np.savez(SY/f"d/pa_{net}_{kind}.npz",**OUT)
show("gauss",[run("gauss") for _ in range(ND)])
# (a)
ds=stream()[0]; R_=[]; tail=lambda k,x:(lambda h:h)(x)
def slope(k,x):
    """gradient at state k+1 (error x), later groups coded, first position restored; also the KL there"""
    xs=[x]
    for j in range(k+1,N): xs.append(z0(xs[-1]+cod(j)(b.H[j]+xs[-1])-(b.H[j+1]-b.H[j])))
    l=gkl(b.H[N]+xs[-1])
    for j in reversed(range(k+1,N)): l=z0(l); l=l+vjp(cod(j),b.H[j]+xs[j-k-1],l)
    return z0(l),klw(b.H[N]+xs[-1])
for k in range(1,N):
    if b.amp[k]==0: continue
    G,ex,eps,e1=parts(k,ds[k]); w_=orth(e1,eps); m,Kl=slope(k,z0(ds[k+1]-e1)); r=[ipw(m,e1),ipw(m,w_),ipw(m,eps)]+[ipw(m,torch.cat([e1[:,:1],torch.roll(e1[:,1:],s,1)],1)) for s in (61,137,263,401,503,593,701,811)]+[K-Kl]; R_.append(np.array(r)/1.)
A=np.array(R_); np.savez(SY/f"d/pa_{net}_{kind}.npz",slopes=A,**OUT); S_=A.sum(0)
fl=S_[3:11].mean(1); say("SLOPE",net,kind,"sum over groups, % of the assembly: eps'",round(100*S_[0].mean()/K.mean(),2),"se",round(100*se(S_[0])/K.mean(),2),"| fresh part w",round(100*S_[1].mean()/K.mean(),2),"se",round(100*se(S_[1])/K.mean(),2),"| original eps",round(100*S_[2].mean()/K.mean(),2),"se",round(100*se(S_[2])/K.mean(),2),"| floor, 8 rolls: mean",round(100*fl.mean()/K.mean(),2),"sd",round(100*fl.std(ddof=1)/K.mean(),2),"| cost of eps' (finite, sum over groups)",round(100*S_[11].mean()/K.mean(),2)); say("  groups with <m,eps'> under every roll",int((A[:,0].mean(1)<A[:,3:11].mean(2).min(1)).sum()),"over every roll",int((A[:,0].mean(1)>A[:,3:11].mean(2).max(1)).sum()),"of",len(A),"; attention, MLP sums %",[round(100*A[i::2,0].mean(1).sum()/K.mean(),2) for i in (1,0)])
