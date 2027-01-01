"""Writes PREDICT-<net>-<kind>.md from d/pred and d/mem, hashes it. usage: mkpred.py net kind "expected true c attn,mlp ranges" "free lines" """
import sys,hashlib,subprocess,numpy as np; from lamarm import *
n,k=sys.argv[1:3]; z=np.load(S/f"d/pred_{n}_{k}.npz"); r=np.load(S/f"d/mem_{n}_{k}.npz")["rows"]; o=r[(r[:,1]==0)&(r[:,2]==1)]; l,e=fit(*rows(n,k)[:,[4,5]].T); S1,v1,v3=float(z["S"]),float(z["v1"]),float(z["v3"].mean()); fn=f"PREDICT-{n}-{k}.md"; assert not (S/fn).exists() and not (S/f"d/true_{n}_{k}.npz").exists()
m=lambda j:[round(float(np.median(o[o[:,0]%2==i,j])),3) for i in (0,1)]; sp=(max(S1,v1,v3)-min(S1,v1,v3))/np.mean([S1,v1,v3])
(S/fn).write_text(f"""# PREDICT-{n}-{k}: frozen before the assembled pass of this arm ({subprocess.getoutput('date')})
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
Predicted joint KL (computed): S' {S1:.4f}, v1 {v1:.4f}, v3 {v3:.4f} (draws {', '.join(f'{x:.4f}' for x in z['v3'])}); K0 (sources carried by the original) {float(z['K0']):.4f}. J, KL between unrelated contexts, {float(z['J']):.3f}.
Spread of S', v1, v3 over their mean: {100*sp:.0f} %. Median a on the law's own stream: {np.median(o[:,3]):.3f}. The arm is {'INFORMATIVE' if sp>.05 and np.median(o[:,3])>.1 else 'UNINFORMATIVE'} by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm {l:.2f} (rms {e:.3f}); on the law's own stream, medians attention, MLP: a {m(3)}, c {m(5)}, null {m(7)}, energy {m(8)}.
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 lam_arm: "one curve" refuted if this lam_arm is over 2 times, or under half, that of another trained arm; held for the pair within 1.5.
{sys.argv[3] if len(sys.argv)>3 else ''}
"""); h=hashlib.sha256((S/fn).read_bytes()).hexdigest(); open(S/"PREDICT.sha256","a").write(f"{h}  {fn}\n"); open(S/"clock.txt","a").write(f"{subprocess.getoutput('date')} {fn} frozen {h[:12]}\n"); print((S/fn).read_text())
