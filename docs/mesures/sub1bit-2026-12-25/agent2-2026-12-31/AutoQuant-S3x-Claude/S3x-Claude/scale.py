"""Descriptive Qwen comparisons for fixed allocations. No fitted scale or choice uses these diagnostics."""
from recount import *
def run(sub):
 cfg,a,t,z,R,L=fetch(sub);s=a['kl'].mean(-1);r=s/s[:,1:2]
 w=R.mean(1);w=np.maximum(w,.01*np.median(w))
 # if preservation errors stay collinear with the error at the central level
 h=s[:,1];x=1-np.sqrt(r)
 unique=['S2','S3','S2vo','PAIRvo','X']
 print('Arm, true gain, old S2 score, /3, /2, slope in amplitude, slope less S1 curvature, with M2 GN/2 contribution')
 m2=sub.parents[1]/'theory10/derive2/M2'
 c=np.load(m2/'ident_0_4.npz')['O'][...,5].mean(axis=-1).reshape(84)
 scores=[w[:,None]*(1-r),w[:,None]*(1-r)/3,w[:,None]*(1-r)/2,w[:,None]*x,w[:,None]*x-h[:,None]*x*x,w[:,None]*x-c[:,None]*x*x]
 err=[]
 for k in unique:
    a=(z['HAND']['F_kl']-z[k]['F_kl']).mean()
    preds=np.array([totals(j,t[k]).sum() for j in scores])
    print(k,np.round(np.r_[a,preds],6))
    err.append(np.abs(preds-a))
 print('descriptive MAE on these five arms',np.round(np.mean(err,0),6))
if __name__=='__main__':run(Path(sys.argv[1]))
