"""A. POST HOC: v3 with the energy 1 + nu a replaced by the probe's own ratio r2 = |eps'|^2/|eps|^2 of the group (one number a group), all else unchanged, same draws. usage: lawE.py q net kinds"""
import sys; from bench4 import *
import v3 as v3_
def memE(o,eps,G,g,z,mode):
    a=G.square().sum(-1,keepdim=True)/g.square().sum(-1,keepdim=True); c=1/(1+o["lam"]*a); return (c-1)*eps+((o["ratio"]-c*c).clamp_min(0)).sqrt()*eps.norm(dim=-1,keepdim=True)*(z@o["L"].T)
net=sys.argv[2]; setnet(net); m0=v3_.mem
for kind in sys.argv[3].split(","):
    setkind(kind); P=torch.load(FD/f"v3_{net}_{kind}.pt",map_location=DEV); r={}
    for nm,f in (("v3",m0),("vE",memE)): v3_.mem=f; law.gen.manual_seed(3); r[nm]=[b.kl(b.H[N]+stream3(P)[N]) for _ in range(2)]
    np.save(SY/f"d/lawE_{net}_{kind}.npy",np.array(r["vE"])); f=SY/f"d/true_{net}_{kind}.npz"; J=float(np.load(f)["joint"]) if f.exists() else float("nan"); say("LAWE",net,kind,"v3 same draws",np.round(r["v3"],4).tolist(),f"{100*(np.mean(r['v3'])/J-1):+.1f} %","| energy of the probe",np.round(r["vE"],4).tolist(),f"{100*(np.mean(r['vE'])/J-1):+.1f} %")
