import os; os.environ["OMP_NUM_THREADS"]="2"
import torch, math; torch.set_num_threads(2); torch.set_grad_enabled(False); torch.manual_seed(0)
def rms(x): return x*(x.shape[-1]**.5)/x.norm(dim=-1,keepdim=True).clamp_min(1e-9)
def rtn(W,n):   # synth2's rule: zero-free uniform grid, best of 60 steps a row
    r=W.square().mean(1,keepdim=True).sqrt(); st={4:.9957,8:.586,16:.3352}[n]; best=None
    for g in torch.linspace(.4,3,60).tolist():
        s=st*g*r; Q=(torch.clamp(torch.floor(W/s),-(n//2),n//2-1)+.5)*s; e=(W-Q).square().sum(1,keepdim=True)
        if best is None: best=[e,Q]
        else: u=e<best[0]; best=[torch.where(u,e,best[0]),torch.where(u,Q,best[1])]
    return best[1]
def cr(e,f): xx=float(e.square().sum()); return float((e*f).sum())/xx, float(f.square().sum())/xx
def kap(c,r): return (r-c*c)/max(1-c*c,1e-6)
def k1(p): p=p.clamp(-1,1) if torch.is_tensor(p) else torch.tensor(p).clamp(-1,1); t=torch.arccos(p); return (torch.sin(t)+(math.pi-t)*torch.cos(t))/math.pi
def k0(p): p=torch.as_tensor(p).clamp(-1,1); return 1-torch.arccos(p)/math.pi
def ridge(u,v,l=1e-3): A=u.T@u; return torch.linalg.solve(A+l*A.diagonal().mean()*torch.eye(len(A)),u.T@v).T
