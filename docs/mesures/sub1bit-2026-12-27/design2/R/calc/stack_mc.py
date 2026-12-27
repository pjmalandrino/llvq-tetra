import numpy as np, math
rng=np.random.default_rng(0); N=400000
T20=math.log(20/12.66); TSH=math.log(22.96/12.66)
# Base: measured test excess 0.727 (CN_s0, 896 steps), times a 9x-steps factor f4**1.585,
# f4 = factor a fourfold on the final, uniform 0.85..0.95 (neuron 56->896 ~0.90 after law correction; product plain 0.83-0.85;
# product recipe 0.954 at 56->224; two-block recipe 0.82 at 896->8199 but first two blocks only).
f4=rng.uniform(0.85,0.95,N); base=0.727*f4**1.585
# seed/test-val noise on a single final read
base+=rng.normal(0,0.02,N)
def tri(lo,mode,hi): return rng.triangular(lo,mode,hi,N)
adds={ # nat on the final, after absorption; negative = gain
 'R0 current recipe vs CN_s0 (stored state, dose, S rule)':tri(-0.05,-0.025,0.0),
 'windows beyond base (base already needs >=512)':tri(-0.04,-0.01,0.0),
 'value channels':tri(-0.05,-0.025,0.005),
 'allocation in place':tri(-0.04,-0.01,0.02),
 'tempered metric':tri(-0.02,-0.003,0.01),
 'widths per matrix':tri(-0.015,-0.003,0.005),
}
stackf=rng.uniform(0.6,1.0,N)   # non-additivity / overlap
p1=sum(adds.values())*stackf
# equal-bits penalty to compare with ShamAN-Q at 0.973 b/w (we sit at 0.983-1.000): +0.01..+0.03
bitpen=rng.uniform(0.01,0.03,N)
# long stage: mixture. works with prob pw; if not, gain = G-only (0..-0.015)
def long(pw,lo,mode,hi):
    w=rng.random(N)<pw
    g=np.where(w,rng.triangular(lo,mode,hi,N),rng.uniform(-0.015,0,N))
    return g*rng.uniform(0.6,0.9,N)  # overlap with 9x block steps and windows
L7=long(0.55,-0.08,-0.03,0.0); L8=long(0.55,-0.18,-0.07,-0.01)
for name,E in [('base only',base),('P1',base+p1),('P2',base+p1+L7),('P3',base+p1+L8)]:
    q=np.percentile(E,[10,50,90]); pp=12.66*np.exp(q)
    print(f"{name:10s} E median {q[1]:.3f} (80% {q[0]:.3f}-{q[2]:.3f}) ppl {pp[1]:.1f} ({pp[0]:.1f}-{pp[2]:.1f}) "
          f"P<20 {np.mean(E<T20):.2f}  P<22.96 same bits as run {np.mean(E<TSH):.2f}  at 0.973 b/w {np.mean(E+bitpen<TSH):.2f}")
print('P1 sum median',np.median(p1),np.percentile(p1,[10,90]))
print('L7 P(gain>0.03)',np.mean(L7/ rng.uniform(0.6,0.9,N)< -0.03))
