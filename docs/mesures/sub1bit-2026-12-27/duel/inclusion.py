"""INCLUSION tables from windows/truth_*.npz: by arm and by third, then by block. No model. Writes d/inclusion.csv and prints markdown."""
from analyze import A; import numpy as np,csv
D=__import__("pathlib").Path(__file__).parent; w=csv.writer(open(D/"d/inclusion.csv","w")); w.writerow("model arm block R_in Q G I_over_C share_I D_over_Rout IgroupsMeasured IgroupsV4 IgroupsV4_fresh_share cos_mean_own cos_mean_true cos_block_draw c_block e_block".split())
print("| model, arm | joint | I/C by thirds, whole block (measured) | energy of I, groups: v4 / measured by thirds | all from n/3 | fresh share of v4's I | cosine, v4's mean part of I with the true I: own stream, true stream (median) | explained energy at best (cos squared) |\n|---|---|---|---|---|---|---|---|")
for tag,r in sorted(A.items(),key=lambda z:(z[1]["model"],z[1]["seen"],z[1]["joint"])):
    t=r["t"]; G,B=t["GR"],t["BL"]; n=len(B); EI=r["p"]["EI"]; EF=G[:,2]; m=(G[:,0]/EF).reshape(n,2); v=(EI.sum(1)/EF).reshape(n,2); fr=(EI[:,1]/EF).reshape(n,2); cl=(G[:,7]/np.sqrt(G[:,3]*G[:,0])); ct=(G[:,8]/np.sqrt(G[:,5]*G[:,0])); th=np.array_split(np.arange(1,n),3); s=lambda x,i:float(np.nansum(x[i])); tot=B[:,2]+B[:,3]+B[:,4]
    for l in range(n):
        g=[2*l,2*l+1]; wr=lambda c,E:np.nansum([c[i]*1 for i in g])/max(np.isfinite([c[i] for i in g]).sum(),1)
        w.writerow([r["model"],r["kind"],l]+[f"{x:.5g}" for x in (B[l,0],B[l,3],B[l,2]/B[l,0] if B[l,0]>0 else np.nan,B[l,4]/B[l,3],B[l,4]/tot[l],(B[l,4]+B[l,5]+B[l,6]+B[l,7])/B[l,1],np.nansum(m[l]),np.nansum(v[l]),np.nansum(fr[l])/max(np.nansum(v[l]),1e-30),wr(cl,0),wr(ct,0),B[l,9],B[l,10],B[l,11])])
    k0=n//3; q=slice(k0,None); print(f"| {tag}{' SEEN' if r['seen'] else ''} | {r['joint']:.3f} | "+" ".join(f"{s(B[:,4]/tot,i)/s(B[:,3]/tot,i):.2f}" for i in th)+" | "+" ".join(f"{np.nansum(v[i])/np.nansum(m[i]):.2f}" for i in th)+f" | {np.nansum(v[q])/np.nansum(m[q]):.2f} | {np.nansum(fr[q])/np.nansum(v[q]):.2f} | {np.nanmedian(cl[2*k0:]):.2f}, {np.nanmedian(ct[2*k0:]):.2f} | {np.nansum(cl[2*k0:]**2*G[2*k0:,0]/EF[2*k0:])/np.nansum(m[q]):.2f} |")
print("\nHow often the per-block energy ratio v4/measured is inside 1.5, blocks from n/3:"); print("; ".join(f"{tag} {np.mean([1/1.5<=a/b<=1.5 for a,b in zip((r['p']['EI'].sum(1)/r['t']['GR'][:,2]).reshape(-1,2).sum(1)[len(r['t']['BL'])//3:],np.nansum((r['t']['GR'][:,0]/r['t']['GR'][:,2]).reshape(-1,2),1)[len(r['t']['BL'])//3:])]):.2f}" for tag,r in A.items()))
print("\nTheir recursion fed by the assembled run (our implementation, bench convention), Rhat/R after the last block, and R:"); o=[]
for tag,r in A.items():
    B=r["t"]["BL"]; x=0.
    for l in range(len(B)): x=(B[l,2]/B[l,0]*x if B[l,0]>0 else 0)+B[l,3]
    o.append(f"{tag} {x/B[-1,1]:.2f} (R {B[-1,1]:.3f}, v4's R over R {B[-1,13]/B[-1,1]:.2f})")
print("; ".join(o))
