import numpy as np,sys
sys.path.insert(0,"theory2"); from maps import M
for w in "qs":
    r=np.load(f"theory2/traj_{w}.npy")[:,:3].mean(2); U,A,B=r.T; n=len(U); c=A-np.r_[0,B[:-1]]; g=B/A; rep=A-B; u=np.diff(np.r_[0,U])
    m,a=M[w,"1.0"]; q=lambda x:[x[i].sum().round(3) for i in np.array_split(np.arange(n),4)]
    print(w,"E0",U[-1].round(3),"SEQ",B[-1].round(3),"| fresh along repaired",c.sum().round(3),q(c),"| repairs",rep.sum().round(3),q(rep)); print("  fresh along unrepaired",q(u),"map",q(m+a),"map attn",q(a),"mlp",q(m)); print("  g quarters",[np.prod(x).round(3) for x in np.array_split(g,4)], "rel err c", )
    # increments: unrepaired minus repaired
    print("  U-B by quarter end",[(U-B)[i[-1]].round(3) for i in np.array_split(np.arange(n),4)], "B/U",[(B/U)[i[-1]].round(3) for i in np.array_split(np.arange(n),4)])
    e=np.load(f"theory2/traj_{w}.npy"); v=e[:,2,:3].mean(1)[-1]/e[:,0,:3].mean(1)[-1]; t=e[:,2,3:].mean(1)[-1]/e[:,0,3:].mean(1)[-1]; print("  val/train ratio",v.round(3),t.round(3))
