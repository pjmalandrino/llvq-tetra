"""memory.csv and tableJ.md from d/. numpy only. usage: tab.py"""
import csv; from lamarm import *; from lamarm import S
AR=[("T","rtn2","rounding",2),("T","rtn3","rounding",3),("T","rtn4","rounding",4),("T","gptqh8","GPTQ on MLP, rounding on attention",3),("T","neurons","1-bit: whole neurons, products in attention",1),("T","product","1-bit: low-rank products",1),("T","mirror","1-bit neurons, error reversed",1),("T","gaus","weight noise, amplitude matched",1),("R","rtn2","rounding",2),("R","rtn3","rounding",3),("R","rtn4","rounding",4),("R","neurons","1-bit: whole neurons, products in attention",1)]
DS={0:"own",1:"common",2:"isotropic"}; W=csv.writer(open(S/"memory.csv","w")); W.writerow("network quantizer description bits group displacement scale a_median a_weighted c_measured c_heldout_quarter c_lamfree energy_ratio energy_lamfree lam_group nu_group displacement_over_h true_a_posthoc true_c_posthoc true_energy_posthoc".split())
out=["| network, arm | joint KL (measured) | S' | K0 | v1 | v3 | F lam-free | 32 train windows | S', v1, v3 spread over 5 % of the joint? | v3 within 10 %? | nearest law |","|---|---|---|---|---|---|---|---|---|---|---|"]
for n,k,ds,bt in AR:
    p=S/f"d/mem_{n}_{k}.npz"
    if not p.exists(): continue
    tr=S/f"d/true_{n}_{k}.npz"; t={int(r[0]):r for r in np.load(tr)["rows"]} if tr.exists() else {}
    for r in np.load(p)["rows"]:
        g=int(r[0]); q=t.get(g) if (r[1]==0 and r[2]==1) else None; W.writerow([n,k,ds,bt,("A" if g%2==0 else "M")+str(g//2),DS[int(r[1])],r[2]]+[f"{x:.5g}" for x in (r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10],r[11],r[14])]+([f"{q[1]:.5g}",f"{q[3]:.5g}",f"{q[5]:.5g}"] if q is not None else ["","",""]))
    if not tr.exists(): continue
    z=np.load(S/f"d/pred_{n}_{k}.npz"); J=float(np.load(tr)["joint"]); V={"S'":float(z["S"]),"K0":float(z["K0"]),"v1":float(z["v1"]),"v3":float(z["v3"].mean())}; f=S/f"d/lawF_{n}_{k}.npy"; V["F"]=float(np.load(f).mean()) if f.exists() else float("nan"); f=S/f"d/rival_{n}_{k}.npy"; V["train"]=float(np.load(f)) if f.exists() else float("nan")
    e={a:100*(v/J-1) for a,v in V.items()}; c=lambda a:"" if V[a]!=V[a] else f"{V[a]:.3f} ({e[a]:+.1f} %)"; L=[V["S'"],V["v1"],V["v3"]]; sp=100*(max(L)-min(L))/J
    out.append(f"| {n} {k} | {J:.4f} | "+" | ".join(c(a) for a in ("S'","K0","v1","v3","F","train"))+f" | {'yes' if sp>5 else 'no'} ({sp:.0f} %) | {'yes' if abs(e['v3'])<=10 else 'no'} | {min(('S'+chr(39),'K0','v1','v3','F'),key=lambda a:abs(e[a]) if e[a]==e[a] else 1e9)} |")
print("\n".join(out)); (S/"tableJ.md").write_text("# tableJ: joint KL (nat, measured) against each law (computed)\nErrors in percent of the measured joint. T trained Qwen3-0.6B-Base, R random twin. 8 validation windows of 1,024, block 0's attention original, one coder seed. 1-bit joints were known before tonight (point 162); all others were frozen first. F on rtn2, rtn3 and the 1-bit arms, and the train-window column on rtn2, rtn3, are post hoc. K, the kernel law, only on gptqh8: 2.106 (-11.5 %).\n\n"+"\n".join(out)+"\n")
