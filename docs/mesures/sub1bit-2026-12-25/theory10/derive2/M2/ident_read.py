import numpy as np,sys
from a1 import R as RS,S,K,sp
z=np.load(sys.argv[1] if len(sys.argv)>1 else "ident_0_4.npz"); O,C,R=z["O"],z["C2"],z["R"]; n=O.shape[2]; D0=np.load("falls.npz")["D"][:,:,:n]
F,A,Kx,Qx,Al,Ql=(O[...,i] for i in range(6)); print(n,"windows. gates: closure |fall-A+KL| max %.1e median %.1e (falls: median |fall| %.1e)"%(np.abs(F-A+Kx).max(),np.median(np.abs(F-A+Kx)),np.median(np.abs(F))))
print("  fall against falls.npz: max gap %.1e ; R against R.npz rel rms %.4f ; Alin against R rel rms %.4f"%(np.abs(F-D0).max(),np.sqrt(((R-RS[:,:,:n])**2).sum()/(R**2).sum()),np.sqrt(((Al-R)**2).sum()/(R**2).sum())))
F,A,Kx,Qx,Al,Ql,R,c,s=(x.mean(2) for x in (F,A,Kx,Qx,Al,Ql,R,C.mean(3),S[:,:,:n])); a,b,c1,c2=A-R,-Kx,Kx-Qx,Qx-Ql
print("fall - R = (a) logit linearisation + (b) -KL ; KL = GN/2 + (c1) KL-quadratic(exact move) + (c2) quadratic(exact)-quadratic(linear move)")
print("fall - (R-GN/2) = (a) - (c1) - (c2)"); fm="%-16s"+" %8.4f"*9; print(("%-16s"+" %8s"*9)%("blocks kind","fall","R","(a)","KL","GN/2","c1","c2","R-GN/2","miss"))
def row(n_,i,k): x=lambda v:v[i][:,k].sum(); print(fm%(n_,x(F),x(R),x(a),x(Kx),x(Ql),x(c1),x(c2),x(R-Ql),x(F-R+Ql)))
al=[0,1,2]
for nm,i in (("0",[0]),("1",[1]),("2",[2]),("3",[3]),("0-3",range(4)),("4-26",range(4,27)),("27",[27]),("4-27",range(4,28)),("0-27",range(28))):
    i=list(i); row(nm+" all",i,al)
    if nm in("0","1","2","3","0-3","4-27"): [row("   "+K[k],i,[k]) for k in range(3)]
rms=lambda v,i:np.sqrt((v[i]**2).mean()); print("rms over groups of the misses (a),(c1),(c2),total: blocks 0-3 %s ; 1-3 %s ; 4-27 %s"%tuple(" ".join("%.4f"%rms(v,i) for v in (a,c1,c2,F-R+Ql)) for i in (slice(0,4),slice(1,4),slice(4,28))))
P={"R":R,"R/2":R/2,"R - S1":R-s,"R - GN/2 (tangent a group)":R-Ql,"R - probes(all)/2":R-c,"A - GN/2":A-Ql,"A - Q(exact)":A-Qx,"R - KL exact":R-Kx}
def sc(p,i): t=F[i]; q=p[i]; return "sum %6.3f/%6.3f rel rms %.2f rank %.2f in kind %s"%(q.sum(),t.sum(),np.sqrt(((q-t)**2).sum()/(t**2).sum()),sp(q,t),[round(float(sp(q[:,k],t[:,k])),2) for k in range(3)])
for nm,i in (("0-27",slice(0,28)),("0-3 (4 a kind)",slice(0,4)),("4-27",slice(4,28))):
    print("price against the fall, blocks",nm); [print("  %-28s %s"%(k,sc(p,i))) for k,p in P.items()]
rk=lambda v:np.argsort(np.argsort(-v,0),0)+1; print("rank position in its kind (1 = dearest) of blocks 0-3: fall | R | R-GN/2 | R-S1 | probes")
for k in range(3): print("  ",K[k],*(list(rk(p)[:4,k]) for p in (F,R,R-Ql,R-s,R-c)))
pos=F>np.median(F)*.1; lg=lambda p:np.abs(np.log(np.maximum(p,1e-5)/np.maximum(F,1e-5)))
print("ratio price/fall, groups with a positive fall: "); [print("  %-28s blocks 0-3 %s | 4-27 median %.2f [%.2f, %.2f]"%(nm,np.round((p/F)[:4][pos[:4]],2),*np.percentile((p/F)[4:][pos[4:]],[50,10,90]))) for nm,p in list(P.items())[:5]]
print("blocks 0-3, group by group: fall, R, (a), GN/2, c1, c2, probes/2"); [print("  ",b,K[k],np.round([x[b,k] for x in (F,R,a,Ql,c1,c2,c)],4)) for b in range(4) for k in range(3)]
M=C.shape[3]; g=np.random.default_rng(0); print("probes a window -> rel rms against GN/2, rank of R - probe/2 with the fall (all, in kind), blocks 0-27")
for m in (1,2,4,8,16):
    if m>M: break
    q=[]
    for _ in range(200):
        x=np.stack([C[:,:,w][:,:,g.permutation(M)[:m]].mean(2) for w in range(n)],-1).mean(-1); q.append((np.sqrt(((x-Ql)**2).sum()/(Ql**2).sum()),sp(R-x,F),*[sp((R-x)[:,k],F[:,k]) for k in range(3)]))
    print("  ",m,np.round(np.median(q,0),2))
B=[[sp(R[i,k]-c[i,k],F[i,k])-sp(R[i,k],F[i,k]) for k in range(3)]+[sp((R-Ql)[i,k],F[i,k])-sp(R[i,k],F[i,k]) for k in range(3)] for i in g.integers(0,28,(1000,28))]; print("rank gain in kind over R, blocks resampled [2.5,50,97.5]: probes then exact GN",np.percentile(B,[2.5,50,97.5],axis=0).round(2).T.tolist())
