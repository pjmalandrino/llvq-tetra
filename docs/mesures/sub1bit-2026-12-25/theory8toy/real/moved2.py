# post hoc: moved errors from the singles alone through the readout: L(sum lam) + h(sum rest); every model on disk
import numpy as np,glob,os
from hlaw import *
H='/Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real/'; t=(5.0,3.439)
for w in 'qsbpxl':
    d=R+'theory6/' if w in 'qsb' else H
    if not os.path.exists(d+f'joint_{w}.npz'): continue
    a=np.concatenate([np.load(f) for f in sorted(glob.glob(d+f'split_{w}_*.npy'))]); J=rows(w,glob.glob(d+f'split_{w}*.log'),d+f'joint_{w}.npz'); V=J[0][7]; L=np.load(d+f'joint_{w}.npz')['L']; o=[]
    for sel,ks in (('all',None),('mlp',1),('attn',0)):
        r=[x for x in J if x[1]==sel and x[2]=='moved'][0]; s=a[a[:,1]==3]; s=s[np.unique(s[:,0],return_index=True)[1]]; s=s if ks is None else s[s[:,0]%2==ks]; l=s[:,5]; q=s[:,6].sum()-V/2*(l**2).sum()
        o.append(f'{sel} KL {r[3]:.3f} ratio {(np.interp(l.sum(),LAM,L)+h(q,t))/r[3]:.2f}')
    print(w,' | '.join(o))
