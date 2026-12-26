# Z = exp(Q) - 1 with Q rebuilt from the singles (rest adds, lambdas add), theory6's moved errors; no fitted number
import re,math
r=[]
for l in open('realsplit2.log'):
    if ' moved ' not in l: continue
    w,sel=l.split()[:2]; f=float(re.search(r'factor ([\d.]+)',l)[1]); q=float(re.search(r'rebuilt from singles: quad ([\d.]+)',l)[1]); Qj=float(re.search(r'quad joint ([\d.]+)',l)[1]); chi=float(re.search(r'softmax ([\d.]+)',l)[1]); Z=chi*Qj; S=Z/f
    r.append((math.expm1(q)/Z,S/Z)); print(f'{w} {sel:4s} Z {Z:.3f} S {S:.3f} | exp(Q_rebuilt)-1 = {math.expm1(q):.3f} ratio {math.expm1(q)/Z:.2f} | exp(Q_joint)-1 ratio {math.expm1(Qj)/Z:.2f} | exp(S)-1 ratio {math.expm1(S)/Z:.2f} | S ratio {S/Z:.2f}')
print('worst error: law %.0f %%, S %.0f %%'%(100*max(abs(a-1) for a,_ in r),100*max(abs(b-1) for _,b in r)))
