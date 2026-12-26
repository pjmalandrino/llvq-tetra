# real models, theory6's files: quad(joint) = V/2 lamF^2 (forgetting, coherent) + rest; does the rest add, do the lambdas add?
import numpy as np,glob,re
R='/Users/pjmalandrino/llvq-sub1bit-runs/theory6/'; V=dict(q=4.79,s=4.52,b=4.47)   # V computed in theory5/orig.py
for w in 'qsb':
    r=np.concatenate([np.load(f) for f in sorted(glob.glob(R+f'split_{w}_*.npy'))]); txt=''.join(open(f).read() for f in glob.glob(R+f'split_{w}*.log'))
    for sel,ks in (('all',None),('mlp',1),('attn',0)):
        for t,name in ((3,'moved'),(1,'flip'),(0,'real')):
            a=r[r[:,1]==t]; a=a if ks is None else a[a[:,0]%2==ks]; a=a[np.unique(a[:,0],return_index=True)[1]]
            m=re.search(rf'JOINT {sel:4s} {name:5s} KL ([\d.]+) .*lamF ([\d.]+) quad ([\d.]+)',txt)
            if not m: continue
            Z,l,Q=map(float,m.groups()); s,q,L=a[:,4].sum(),a[:,6].sum(),a[:,5].sum(); f=V[w]/2*l*l
            f1=V[w]/2*(a[:,5]**2).sum()
            print(f'{w} {sel:4s} {name:5s} factor {Z/s:.2f} | lam sum {L:.3f} joint {l:.3f} ratio {l/L:.2f} | quad joint {Q:.3f} = forgetting {f:.3f} + rest {Q-f:.3f}; singles {q:.3f} (forgetting {f1:.3f}); rest ratio {(Q-f)/(q-f1):.2f} | softmax {Z/Q:.2f} | rebuilt from singles: quad {q-f1+V[w]/2*L*L:.3f}, over joint quad {(q-f1+V[w]/2*L*L)/Q:.2f} | median lam/energy(state) shrink {np.sum(a[:,7])/np.sum(a[:,8]):.2f}')
