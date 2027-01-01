"""Finite conditional readout. Inputs have ALREADY applied the stored first position and final norm.
One price window, positions 0..T-2, order unchanged. No token labels are needed.
project(h) may use a device. Return its logits for only the requested chunk, as a NumPy matrix.
"""
import numpy as np
from scipy.special import log_softmax
def evaluate(teacher, variants, project, centre=1464, chunk=32):
    if centre not in variants or chunk<1:raise ValueError('bad centre or chunk')
    n=len(teacher)
    assert n>0 and all(tuple(v.shape)==tuple(teacher.shape) for v in variants.values())
    ans={k:np.zeros(6,np.float64) for k in variants}
    for lo in range(0,n,chunk):
        sl=slice(lo,lo+chunk)
        def logits(h):
            z=np.asarray(project(h[sl]),np.float64)
            assert z.ndim==2 and z.shape[1]>=2 and len(z)==len(teacher[sl]) and np.isfinite(z).all()
            return z
        zt=logits(teacher)
        lp=log_softmax(zt,axis=1)
        p=np.exp(lp); best=zt.argmax(1); ix=np.arange(len(zt))
        z0=logits(variants[centre])
        lq=log_softmax(z0,axis=1); q=np.exp(lq)
        assert z0.shape==zt.shape
        for k,h in variants.items():
            z=z0.copy() if k==centre else logits(h)
            assert z.shape==zt.shape
            lv=log_softmax(z,axis=1)
            loss=(p*(lp-lv)).sum()
            a=((p-q)*(z-z0)).sum()
            b=(q*(lq-lv)).sum()
            agreement=(z.argmax(1)==best).sum()
            teacher_logit=z[ix,best].copy()
            # z is a temporary projection, never mutate supplied tensors
            other=z.copy()
            other[ix,best]=-np.inf
            gap=(teacher_logit-other.max(1)).sum()
            ans[k]+=np.array([loss,agreement,gap,a,b,a-b])
    keys=('kl','agreement','teacher_winner_margin','linear_gain','divergence','gain')
    out={k:dict(zip(keys,map(float,row/n))) for k,row in ans.items()}
    for k,r in out.items():
        assert abs(out[centre]['kl']-r['kl']-r['gain'])<1.e-8*(1+abs(r['kl']))
    return out

def selftest():
    from scipy.special import softmax
    from scipy.stats import entropy
    rng=np.random.default_rng(108)
    teacher=rng.normal(size=(105,32)); m=rng.normal(size=(32,77))
    h={k:teacher+sigma*rng.normal(size=teacher.shape) for k,sigma in [(1128,.6),(1464,.4),(1848,.5),(2280,.2)]}
    h[9999]=teacher
    h[7777]=h[1464].copy()
    top=teacher@m
    targets=top.argmax(1)
    for chunk in (1,7,32,105,200):
        r=evaluate(teacher,h,lambda t:t@m,chunk=chunk)
        for k,v in h.items():
            z=v@m
            oracle=entropy(softmax(top,axis=1),softmax(z,axis=1),axis=1).mean()
            np.testing.assert_allclose(r[k]['kl'],oracle,atol=1.e-10)
            np.testing.assert_allclose(r[k]['agreement'],(targets==z.argmax(1)).mean())
            margin=np.mean([row[j]-np.delete(row,j).max() for row,j in zip(z,targets)])
            np.testing.assert_allclose(r[k]['teacher_winner_margin'],margin,atol=1.e-10)
        assert abs(r[9999]['kl'])<1.e-10 and r[9999]['agreement']==1. and abs(r[7777]['gain'])<1.e-12
    print('PASS 5 chunk sizes, 6 synthetic variants. Identity, KL, agreement, margins and identical inputs.')
if __name__=='__main__':selftest()
