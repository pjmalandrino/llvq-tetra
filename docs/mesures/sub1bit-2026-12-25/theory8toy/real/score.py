import re,glob,numpy as np,sys
from hlaw import *
HERE='/Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real/'; t=(5.0,3.439); ws=[w for w in sys.argv[1:]]
old=[]; 
for w in 'qsb': old+=rows(w,glob.glob(R+f'theory6/split_{w}*.log'),R+f'theory6/joint_{w}.npz')
c=np.median([r[3]/r[5] for r in old if r[2]=='moved']); print('rival c %.3f'%c); E1=[];E2=[];E3=[]
for w in ws:
    J=rows(w,[HERE+f'split_{w}.log'],HERE+f'joint_{w}.npz'); V=J[0][7]; a=np.load(HERE+f'split_{w}_0.npy'); z=np.load(HERE+f'joint_{w}.npz'); f=z['f'].astype(np.float64); W=((f-f.mean(0))**2).sum(); print('==',w,'V %.2f'%V)
    for kind,tt in (('moved',3),('real',0),('flip',1)):
        for sel,ks in (('all',None),('mlp',1),('attn',0)):
            r=[x for x in J if x[1]==sel and x[2]==kind][0]; s=a[a[:,1]==tt]; s=s if ks is None else s[s[:,0]%2==ks]; S,l,q,E=s[:,4].sum(),s[:,5],s[:,6].sum(),s[:,8].sum()
            Qh=q-V/2*(l**2).sum()+V/2*l.sum()**2; d=z[f'{sel}_{kind}'].astype(np.float64)-f; d-=d.mean(0); Ej=(d**2).sum()/W; rest=(r[5]-V/2*r[4]**2)/(q-V/2*(l**2).sum())
            print(f'{sel:4s} {kind:5s} KL {r[3]:.3f} S {S:.3f} factor {r[3]/S:.2f} | Qhat {Qh:.3f} Q {r[5]:.3f} | LINE1 exp(Qhat)-1 {np.expm1(Qh):.3f} ratio {np.expm1(Qh)/r[3]:.2f} plain sum {S/r[3]:.2f} | energy ratio {Ej/E:.2f} lam ratio {r[4]/l.sum():.2f} rest ratio {rest:.2f} | Q/sumQ {r[5]/q:.2f} chi {r[3]/r[5]:.2f} | READOUT {pred(r,t):.3f} ratio {pred(r,t)/r[3]:.2f} rival cQ {c*r[5]/r[3]:.2f}')
            if kind=='real': E1.append(pred(r,t)/r[3]-1); E2.append(c*r[5]/r[3]-1)
    for r in J:
        if r[2] in('src','T','R'): print(f'{r[1]:4s} {r[2]:5s} KL {r[3]:.3f} Q {r[5]:.3f} lamF {r[4]:.3f} READOUT ratio {pred(r,t)/r[3]:.2f}')
print('real rows: law mean abs %.1f%% worst %.1f%%; rival mean abs %.1f%% worst %.1f%%'%tuple(100*x for x in (np.abs(E1).mean(),np.abs(E1).max(),np.abs(E2).mean(),np.abs(E2).max())))
