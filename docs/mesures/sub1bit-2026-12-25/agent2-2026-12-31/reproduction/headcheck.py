"""Contrôle algébrique indépendant pour la formule utilisable sur un vrai RMSNorm."""
import numpy as np
rng=np.random.default_rng(216)
h=rng.normal(size=(27,32))
v=rng.normal(size=h.shape)
W=rng.normal(size=(32,19))
s2=(h*h).mean(-1,keepdims=True)+1e-5
b=(h*v).mean(-1,keepdims=True)/s2
m=(v*v).mean(-1,keepdims=True)/s2
z=lambda y:(y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5))@W
dz=(v/np.sqrt(s2))@W-b*z(h)
d2=(b*b-m)*z(h)-2*b*dz
ref=(((3*b*b-m)*h-2*b*v)/np.sqrt(s2))@W
rel=lambda q:np.linalg.norm(q-d2)/np.linalg.norm(d2)
print('direct formula relative gap',rel(ref))
assert rel(ref)<1e-14
for eps in [.1,.01,.001,.0001]:
    est=(z(h+eps*v)+z(h-eps*v)-2*z(h))/eps**2
    print(eps,rel(est))
assert rel(est)<2e-7
