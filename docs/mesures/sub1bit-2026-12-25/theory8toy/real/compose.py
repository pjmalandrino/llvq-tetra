# exploratory, singles only: what do the singles' saved numbers say of the TRUE joint's Q? (old models q,s,b and p,x,l when present)
import numpy as np,glob,os,re
from hlaw import *
H='/Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real/'
t=(5.0,3.439)
for w in 'qsbpxl':
    d=R+'theory6/' if w in 'qsb' else H
    if not os.path.exists(d+f'joint_{w}.npz'): continue
    a=np.concatenate([np.load(f) for f in sorted(glob.glob(d+f'split_{w}_*.npy'))]); J=rows(w,glob.glob(d+f'split_{w}*.log'),d+f'joint_{w}.npz'); V=J[0][7]; L=np.load(d+f'joint_{w}.npz')['L']
    for sel,ks in (('all',None),('mlp',1),('attn',0)):
        r=[x for x in J if x[1]==sel and x[2]=='real'][0]; s=a[a[:,1]==0]; s=s[np.unique(s[:,0],return_index=True)[1]]; s=s if ks is None else s[s[:,0]%2==ks]
        S,q,l=s[:,4].sum(),s[:,6].sum(),s[:,5].sum(); Z=np.interp(l,LAM,L)+h(max(q-V/2*l*l,0),t); Z2=np.interp(r[4],LAM,L)+h(max(q-V/2*r[4]**2,0),t)
        print(f'{w} {sel:4s} KL {r[3]:.3f} | S/KL {S/r[3]:.2f} | Q/sumQ {r[5]/q:.2f} | singles only: L(sum lam)+h(sum Q - V/2 (sum lam)^2) ratio {Z/r[3]:.2f} | with the joint lambda {Z2/r[3]:.2f}')
