# retrodiction from journal numbers already printed in theory5/NOTES.md and FINDINGS 137,138 (real models; not new measurements)
import numpy as np
rows=[('Q06 raw',1.971,.557,1.102),('Q06 down',1.241,.331,.324),('CN_s0',1.016,.221,.136),('CN_s0 g',.701,.208,.118),
('SM raw',1.985,.549,1.050),('SM down',1.694,.421,.541),('Q17 z0',.976+.05,.245,.165),('CR.5 g',1.481,.410,.520),('CR.75 g',1.104,.314,.285),('CR1 g',.856,.240,.164),('CR1.5 g',.537,.140,.057),('CR2 g',.282,.074,.015)]
r=np.array([a[1]/a[2] for a in rows])
for a,x in zip(rows,r): print(f'{a[0]:9s} KL {a[1]:.3f} lam {a[2]:.3f} KL/lam {x:.2f}  (L/Z)/lam {a[3]/a[1]/a[2]:.2f}')
print('KL/lam median %.2f min %.2f max %.2f'%(np.median(r),r.min(),r.max()))
