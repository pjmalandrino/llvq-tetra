"""PR 73 / 31 décembre. Analyses complémentaires sans poids propriétaires."""
from math import log, cosh, tanh, sqrt
from statistics import median
import csv
from pathlib import Path
import numpy as np

def exact_examples():
    # Deux branches résiduelles. h0=1, F1=-1, F2(h)=h-10*b.
    # Gains 1 - g1/2 et 1 - g2/10. Tête avec logits (h2+10*b,0).
    # D(t): espérance de (q-p)z'' ; les courbures fixes sont nulles.
    nodes,weights=np.polynomial.legendre.leggauss(40)
    ell=lambda z:log(cosh(z/2))
    print("b  L  iso  gap  integrated_G   integrated_D   D/L  D/gap")
    for b in [.03,.07]:
        def logits(u,v):
            h1=1-(1-.5*u)
            h2=h1+(1-.1*v)*(h1-10*b)
            z=h2+10*b
            assert abs(z-(u+b*v-.05*u*v))<1e-14
            return z
        L=ell(logits(1,1))
        iso=ell(logits(1,0))+ell(logits(0,1))
        G,D=0.,0.
        for t,w in zip((nodes+1)/2,weights/2):
            z=logits(t,t)
            D+=w*(1-t)*(-.1)*.5*tanh(z/2)
            G+=w*(1-t)*(1+b-.1*t)**2/(4*cosh(z/2)**2)
        assert abs(G+D-L)<1e-14 and abs(D/L)<.05
        print(*(f'{x:.8f}' for x in (b,L,iso,L-iso,G,D,D/L,D/(L-iso))))

def projection(p,q_off_k,q_off_kj,v,w=None):
    """Prendre une seule paire nue à la fois, avant les signes du quadruplet.
    p, q_off_k, q_off_kj : distributions de forme (..., vocabulaire).
    v : vecteur logit direct de la PAIRE, au nœud complet.
    w : poids de quadrature et de moyenne (...), positifs. Ne pas pooler les paires.
    Décomposition géométrique descriptive. Aucun résultat Qwen dans ce script.
    """
    mu=(p+q_off_k+q_off_kj)/3
    a=q_off_k-q_off_kj
    b=q_off_kj-p
    v=v-np.sum(v*mu,axis=-1,keepdims=True)
    if w is None:w=np.ones(mu.shape[:-1])
    if np.any(w<0) or not np.any(w>0):raise ValueError("Poids invalides")
    w=w/np.sum(w)
    def dot(x,y):
        return float(np.sum(w*np.sum(x*y,axis=-1)))
    inv=np.divide(1.,mu,where=mu>0,out=np.zeros_like(mu))
    aa,ab,bb,vv,U,R=dot(a,a*inv),dot(a,b*inv),dot(b,b*inv),dot(v,v*mu),dot(a,v),dot(b,v)
    if aa<=0:raise ValueError('UP sans direction')
    gamma=ab/aa
    perp=R-gamma*U
    bound=sqrt(max(0,bb-gamma**2*aa)*max(0,vv-U**2/aa))
    return dict(up=U,rest=R,gamma=gamma,overlap=gamma*U,perp=perp,bound=bound,
                predicted_negative=(gamma*U < -bound))

def test_projection():
    rng=np.random.default_rng(3126)
    for _ in range(50):
        p,q,r=rng.dirichlet(np.ones(6),size=(3,17))
        v=rng.normal(size=q.shape)
        d=projection(p,q,r,v,rng.random(17))
        assert abs(d['perp'])<=d['bound']+1e-12
        if d['predicted_negative']:assert d['rest']<0
    # Recouvrement positif et UP négatif n'impliquent pas REST négatif.
    r=np.array([[.33,.33,.34]])
    q=r+np.array([[.01,-.01,0.]])
    p=r-np.array([[.01,0.,-.01]])
    d=projection(p,q,r,np.array([[0.,1.,-1.]]))
    assert d['up']<0 and d['gamma']>0 and d['rest']>0
    print('positive overlap, opposite signs (counterexample):',d)

def print_summary():
    path=Path(__file__).with_name('level.csv')
    rows=list(csv.DictReader(path.open()))
    assert len(rows)==36 and len({(r['seed'],r['arm']) for r in rows})==36
    for arm in ('mask','round','gain'):
        part=[{k:float(v) for k,v in row.items() if k!='arm'} for row in rows if row['arm']==arm]
        assert len(part)==12
        for r in part:
            assert abs(r['gap']-r['gapD']-r['gapG']-r['gapK'])<1e-8
            assert r['D']==r['gapD']
        print(arm,'median L, gap, Ggap, D, Kgap:',*(round(median(r[k] for r in part),7) for k in ('level','gap','gapG','D','gapK')))
        print('count D<0 ; gap>0 ; both ; |D|/L<5% :',
            sum(r['D']<0 for r in part),sum(r['gap']>0 for r in part),
            sum(r['D']<0<r['gap'] for r in part),sum(abs(r['D']/r['level'])<.05 for r in part))
        print('median |D|/L:',round(median(abs(r['D']/r['level']) for r in part),6),
              'max abs closure:',max(abs(r['close']) for r in part),
              'max quadrature shift:',max(abs(r['abs_6_12']) for r in part))

if __name__=='__main__':
    exact_examples()
    test_projection()
    print_summary()
