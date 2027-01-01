import numpy as np,glob,sys
sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
for w in sys.argv[1:]:
    A=np.concatenate([np.load(p) for p in sorted(glob.glob(f"split_{w}_*.npy"))]); A=A[np.lexsort((A[:,1],A[:,0]))]; LG=np.load(f"joint_{w}.npz")["L"] if glob.glob(f"joint_{w}.npz") else None
    lam=np.array([0,.02,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.8,.9,1.]); g=lambda t,c:{int(r[0]):r[c] for r in A if r[1]==t}
    R,F,M=g(0,4),g(1,4),g(3,4); ks=sorted(R); a=lambda d,kk=ks:np.array([d[k] for k in kk]); tau=a(g(0,2))
    print(f"\n{w}: S real {a(R).sum():.3f} sign-in-place {a(F).sum():.3f} moved {a(M).sum():.3f}")
    if LG is not None:
        for t,nm in ((0,"real"),(1,"flip"),(3,"moved")): l=a(g(t,5)); Lk=np.interp(l.clip(0),lam,LG); print(f"   {nm}: sum lamF {l.sum():.3f}, sum of L(lam_k) {Lk.sum():.4f} = {Lk.sum()/a(g(t,4)).sum():.1%} of S; largest {Lk.max():.4f} at group {ks[int(Lk.argmax())]}; sum N {a(g(t,4)).sum()-Lk.sum():.3f}")
    c,al=a(R)/a(M),a(F)/a(M); ke=np.array(ks)
    for nm,q in (("all",ke>=0),("attn",ke%2==0),("mlp",ke%2==1)): print(f"   {nm}: medians c real/moved {np.median(c[q]):.2f} [{np.quantile(c[q],.25):.2f},{np.quantile(c[q],.75):.2f}], flip/moved {np.median(al[q]):.2f}, real/flip {np.median((c/al)[q]):.2f} | sums c {a(R)[q].sum()/a(M)[q].sum():.2f} flip/moved {a(F)[q].sum()/a(M)[q].sum():.2f} | spearman(c,tau) {sp(c[q],tau[q]):.2f} (alpha,tau) {sp(al[q],tau[q]):.2f}")
    k3=sorted(g(4,4)); q=lambda t,c=4:a(g(t,c),k3); r=lambda x,y:x/y
    print(f"   third of the groups n={len(k3)}: -f/f median {np.median(q(2)/q(0)):.2f} (block 0 attn {q(2)[0]/q(0)[0]:.2f}) | c of T (linear in stream) median {np.median(q(4)/q(6)):.2f}, c of R {np.median(q(5)/q(7)):.2f}, c of f {np.median(q(0)/q(3)):.2f} | site energy share of T {np.median(q(4,3)/q(0,3)):.2f} R {np.median(q(5,3)/q(0,3)):.2f} | KL(T)/KL(f) {np.median(q(4)/q(0)):.2f} KL(R)/KL(f) {np.median(q(5)/q(0)):.2f}, sums excl. A0: T {q(4)[1:].sum()/q(0)[1:].sum():.2f} R {q(5)[1:].sum()/q(0)[1:].sum():.2f}; A0: f {q(0)[0]:.3f} T {q(4)[0]:.3f} R {q(5)[0]:.3f} moved f {q(3)[0]:.3f} | per unit site energy, T over R: real {np.median(q(4)/q(4,3)/(q(5)/q(5,3))):.2f} moved {np.median(q(6)/q(6,3)/(q(7)/q(7,3))):.2f} | lamF share: T {q(4,5)[1:].sum()/q(0,5)[1:].sum():.2f} R {q(5,5)[1:].sum()/q(0,5)[1:].sum():.2f}; quad share T {q(4,6)[1:].sum()/q(0,6)[1:].sum():.2f} | sum lamF f T R mvd {q(0,5).sum():.3f} {q(4,5).sum():.3f} {q(5,5).sum():.3f} {q(3,5).sum():.3f}")
    print("   k, tau, c, flip/moved:",[(int(k),round(t,2),round(x,2),round(y,2)) for k,t,x,y in zip(ks,tau,c,al)][:8],"...")
    L=lambda t,c=5:q(t,c)
    print("   lambda even/odd in the error (thirds): sum lamF f %.3f, -f %.3f -> even part %.3f odd part %.3f; flip %.3f moved %.3f; T moved %.3f R moved %.3f | lamS f %.3f -f %.3f T %.3f R %.3f moved %.3f"%(L(0).sum(),L(2).sum(),(L(0)+L(2)).sum()/2,(L(0)-L(2)).sum()/2,L(1).sum(),L(3).sum(),L(6).sum(),L(7).sum(),*[L(t,7).sum() for t in (0,2,4,5,3)]))
    b=np.array(k3)>1; print("   same without block 0: f %.3f -f %.3f T %.3f R %.3f moved %.3f; T energy share %.2f, T/f KL %.2f"%(*[L(t)[b].sum() for t in (0,2,4,5,3)],np.median((q(4,3)/q(0,3))[b]),q(4)[b].sum()/q(0)[b].sum()))
