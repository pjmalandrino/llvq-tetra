# KL = L(lamF) + h(Qp), Qp = quad - V/2 lamF^2; h(Q) = Q (1 + a Q/(b+Q)); a,b from MOVED rows only of q,s,b; L and V from the original model (saved grid)
import re,glob,numpy as np,sys
from scipy.optimize import least_squares
R='/Users/pjmalandrino/llvq-sub1bit-runs/'
LAM=np.array([0,.02,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.8,.9,1.])
def rows(w,logs,npz):
    L=np.load(npz)['L']; V=2*np.interp(.05,LAM,L)/.05**2; o=[]
    for f in logs:
        for m in re.finditer(r'JOINT (\w+)\s+(\w+)\s+KL ([\d.]+) lam (\S+) L \S+ N \S+ lamF ([-\d.]+) quad ([\d.]+)',open(f).read()): o.append((w,m[1],m[2],float(m[3]),float(m[5]),float(m[6]),np.interp(float(m[5]),LAM,L),V))
    return o
h=lambda Q,t:Q*(1+t[0]*Q/(t[1]+Q))
def pred(r,t): return r[6]+h(max(r[5]-r[7]/2*r[4]**2,0),t)
if __name__=='__main__':
    X=[]
    for w in 'qsb': X+=rows(w,glob.glob(R+f'theory6/split_{w}*.log'),R+f'theory6/joint_{w}.npz')
    mv=[r for r in X if r[2]=='moved']; print('rows',len(X),'V',{r[0]:round(r[7],2) for r in X})
    t=least_squares(lambda t:[np.log(pred(r,t)/r[3]) for r in mv],[.6,.2],bounds=([0,0],[5,5])).x; print('a,b from',len(mv),'moved rows:',t.round(3))
    for k in ('moved','flip','real','T','R'):
        e=np.array([pred(r,t)/r[3] for r in X if r[2]==k]); print(k,e.round(2),'mean %.3f worst %.0f%%'%(e.mean(),100*abs(e-1).max()))
    e=np.array([r[3]and np.expm1(r[5])/r[3] for r in X if r[2] in('real','flip')]); print('exp(Q)-1 on in place',e.round(2))
