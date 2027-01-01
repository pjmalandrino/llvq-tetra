# theory6's saved files only: moved errors, joint over sum = body (final-state error energy) x readout (KL per energy)
import numpy as np,glob
R='/Users/pjmalandrino/llvq-sub1bit-runs/theory6/'
KL={'q':dict(all=1.145,mlp=.447,attn=.332),'s':dict(all=1.975,mlp=1.073),'b':dict(all=.943,mlp=.457,attn=.190)}
import re
for w in 'qsb':
    r=np.concatenate([np.load(f) for f in sorted(glob.glob(R+f'split_{w}_*.npy'))]); z=np.load(R+f'joint_{w}.npz')
    txt=''.join(open(f).read() for f in glob.glob(R+f'split_{w}*.log'))
    f=z['f'].astype(np.float64); W=((f-f.mean(0))**2).sum(); n=len(f)
    for sel,ks in (('all',None),('mlp',1),('attn',0)):
        for t,name in ((0,'real'),(3,'moved'),(1,'flip')):
            a=r[r[:,1]==t]; a=a if ks is None else a[a[:,0]%2==ks]
            a=a[np.unique(a[:,0],return_index=True)[1]]
            m=re.search(rf'JOINT {sel:4s} {name:5s} KL ([\d.]+)',txt); 
            if not m: continue
            Z=float(m[1]); g=z[f'{sel}_{name}'].astype(np.float64); d=g-f; d-=d.mean(0); Ej=(d**2).sum()/W
            s=a[:,4].sum(); E=a[:,8].sum(); q=a[:,6].sum()
            mq=float(re.search(rf'JOINT {sel:4s} {name:5s} .*quad ([\d.]+)',txt)[1])
            print(f'{w} {sel:4s} {name:5s} groups {len(a)} sumKL {s:.3f} joint {Z:.3f} ratio {Z/s:.2f} | energy sum {E:.3f} joint {Ej:.3f} ratio {Ej/E:.2f} | KL per energy ratio {Z/s/(Ej/E):.2f} | quad: ratio {mq/q:.2f}  joint KL/quad {Z/mq:.2f} singles KL/quad {s/q:.2f}')
