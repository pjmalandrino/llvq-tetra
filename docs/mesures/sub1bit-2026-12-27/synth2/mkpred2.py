"""As mkpred.py, with K0 and the lam-free law F in the frozen table. usage: mkpred2.py net kind "extra lines" """
import sys,hashlib,subprocess,numpy as np; from lamarm import *
n,k=sys.argv[1:3]; z=np.load(S/f"d/pred_{n}_{k}.npz"); F=np.load(S/f"d/lawF_{n}_{k}.npy"); r=np.load(S/f"d/mem_{n}_{k}.npz")["rows"]; o=r[(r[:,1]==0)&(r[:,2]==1)]; R_=rows(n,k); l,e=fit(R_[:,4],R_[:,5]); en=np.sqrt(((R_[:,5]-R_[:,7])**2).mean()); S1,v1,v3,K0,f=float(z["S"]),float(z["v1"]),float(z["v3"].mean()),float(z["K0"]),float(F.mean()); fn=f"PREDICT-{n}-{k}.md"; assert not (S/fn).exists() and not (S/f"d/true_{n}_{k}.npz").exists()
m=lambda j:[round(float(np.median(o[o[:,0]%2==i,j])),3) for i in (0,1)]; L=[S1,v1,v3]; sp=(max(L)-min(L))/np.mean(L); D=subprocess.getoutput("date")
(S/fn).write_text(f"""# PREDICT-{n}-{k}: frozen before any assembled pass of this arm ({D})
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | {S1:.4f} |
| K0 sources carried by the original, no answer | {K0:.4f} |
| v1 (law.py unchanged) | {v1:.4f} |
| v3 memory law, unchanged | {v3:.4f} (draws {', '.join(f'{x:.4f}' for x in z['v3'])}) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | {f:.4f} (draws {', '.join(f'{x:.4f}' for x in F)}) |
J, KL between unrelated contexts, {float(z['J']):.3f}. Rival (assembly on 32 train windows): frozen apart in RIVAL-{n}-{k}.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: {100*sp:.0f} %. Median a on the law's own stream: {np.median(o[:,3]):.3f}. {'INFORMATIVE' if sp>.05 and np.median(o[:,3])>.1 else 'UNINFORMATIVE'} by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm {l:.2f} (rms {e:.3f}); lam-free curve rms {en:.3f}; on the law's own stream, medians attention, MLP: a {m(3)}, c {m(5)}, lam-free c {m(7)}, energy {m(8)}.
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
{sys.argv[3] if len(sys.argv)>3 else ''}
"""); h=hashlib.sha256((S/fn).read_bytes()).hexdigest(); open(S/"PREDICT.sha256","a").write(f"{h}  {fn}\n"); open(S/"clock.txt","a").write(f"{D} {fn} frozen {h[:12]}\n"); print((S/fn).read_text())
