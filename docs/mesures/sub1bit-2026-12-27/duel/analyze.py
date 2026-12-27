"""table.csv, figure.csv and the readings of every line from windows/*.npz. No model."""
import numpy as np,csv,sys,re; from pathlib import Path
D=Path(__file__).parent; W=D/"windows"; LAWS=("Sp","K0","added","v1","F","v3","v4","train"); NM={"Sp":"S' (plain sum)","train":"assembly on 32 train windows"}
SEEN1="neurons product rdel gaus rdelr gausr mirror".split()
def jk(x,y):
    """mean(x)/mean(y)-1 and its jackknife standard error over windows; y paired"""
    n=len(y); r=x.mean()/y.mean()-1; l=np.array([(x.sum()-x[i])/(y.sum()-y[i])-1 for i in range(n)]); return r,((n-1)/n*((l-l.mean())**2).sum())**.5
A={}
for f in sorted(W.glob("truth_*.npz")):
    tag=f.name[6:-4]; m,kind=tag.split("_",1); p=np.load(W/f"pred_{tag}.npz"); t=np.load(f); j=t["joint"]; J=float(p["J"]); r=dict(model=m,kind=kind,joint=j.mean(),jse=j.std(ddof=1)/len(j)**.5,J=J,scored=j.mean()<=J/2,seen=kind in SEEN1 or kind[:3]=="one",S=p["Sp"].mean(),t=t,p=p,err={},se={},pred={},pw={})
    for n in LAWS:
        x=np.load(W/f"train_{tag}.npz")["tr"] if n=="train" else p[n].mean(0); r["pred"][n]=x.mean(); r["pw"][n]=x
        if n=="train": e=x.mean()/j.mean()-1; r["err"][n]=e; r["se"][n]=(1+e)*((x.std(ddof=1)/x.mean())**2/len(x)+(j.std(ddof=1)/j.mean())**2/len(j))**.5       # not paired: other windows
        else: r["err"][n],r["se"][n]=jk(x,j)
    A[tag]=r
if __name__=="__main__":
    with open(D/"table.csv","w") as f, open(D/"figure.csv","w") as g:
        c,h=csv.writer(f),csv.writer(g); c.writerow("model arm contestant prediction_nat joint_nat joint_se_nat error_pct error_se_pct status seen_before windows draws".split()); h.writerow("model arm plain_sum_nat joint_nat joint_over_ceiling contestant signed_error_pct se_pct status seen_before".split())
        for tag,r in sorted(A.items(),key=lambda z:(z[1]["model"],z[1]["seen"],z[1]["joint"])):
            st="scored" if r["scored"] else "plotted"
            for n in LAWS: c.writerow([r["model"],r["kind"],n,f"{r['pred'][n]:.5f}",f"{r['joint']:.5f}",f"{r['jse']:.5f}",f"{100*r['err'][n]:.2f}",f"{100*r['se'][n]:.2f}",st,int(r["seen"]),32,1 if n in("Sp","K0","train") else 2]); h.writerow([r["model"],r["kind"],f"{r['S']:.5f}",f"{r['joint']:.5f}",f"{r['joint']/r['J']:.4f}",n,f"{100*r['err'][n]:.2f}",f"{100*r['se'][n]:.2f}",st,int(r["seen"])])
    print("| model, arm | sum S' | joint (se) | joint/S' | "+" | ".join(LAWS)+" |"); print("|"+"---|"*(4+len(LAWS)))
    for tag,r in sorted(A.items(),key=lambda z:(z[1]["model"],z[1]["seen"],z[1]["joint"])): print(f"| {tag}{'' if r['scored'] else ' (plotted)'}{' SEEN' if r['seen'] else ''} | {r['S']:.4f} | {r['joint']:.4f} ({r['jse']:.4f}) | {r['joint']/r['S']:.2f} | "+" | ".join(f"{100*r['err'][n]:+.1f} ({100*r['se'][n]:.1f})" for n in LAWS)+" |")
    sets={"unseen scored, "+m:[r for r in A.values() if r["model"]==m and r["scored"] and not r["seen"]] for m in "qsl"}; sets["unseen scored, all"]=[r for r in A.values() if r["scored"] and not r["seen"]]; sets["SEEN, scored"]=[r for r in A.values() if r["scored"] and r["seen"]]
    print("\nmean absolute error % / worst (signed)"); print("| set | arms | "+" | ".join(LAWS)+" |"); print("|"+"---|"*(2+len(LAWS)))
    for s,R in sets.items():
        if R: print(f"| {s} | {len(R)} | "+" | ".join(f"{100*np.mean([abs(r['err'][n]) for r in R]):.1f} / {100*max((r['err'][n] for r in R),key=abs):+.0f}" for n in LAWS)+" |")
    U=sets["unseen scored, all"]
    if not U: raise SystemExit
    print("\npaired differences of mean |error|, v4 minus rival, points (bootstrap over windows inside each arm, 2000):"); g=np.random.default_rng(0)
    def mae(n,ix): return np.mean([abs(r["pw"][n][i].mean()/r["t"]["joint"][i].mean()-1) for r,i in zip(R,ix)])
    for s in [k for k in sets if sets[k] and "unseen" in k]:
        R=sets[s]; o=[]
        for n in ("K0","added","v1","F","v3","Sp"):
            b=[]
            for _ in range(2000): ix=[g.integers(0,32,32)]*len(R); b.append(mae("v4",ix)-mae(n,ix))
            f0=[np.arange(32)]*len(R); o.append(f"{n} {100*(mae('v4',f0)-mae(n,f0)):+.1f} [{100*np.percentile(b,2.5):+.1f}, {100*np.percentile(b,97.5):+.1f}]")
        print(" ",s,"; ".join(o))
    print("\nV1:"); 
    for r in U:
        if .1<=r["joint"]<=4: e,s=r["err"]["v4"],r["se"]["v4"]; lo,hi=abs(e)-1.96*s,abs(e)+1.96*s; print("  ",r["model"],r["kind"],f"{100*e:+.1f} ({100*s:.1f})","within 15" if hi<=.15 else "over 15" if lo>.15 else "not decided at 15 ("+("in" if abs(e)<=.15 else "out")+")","over 25" if lo>.25 else "" if hi<=.25 else "not decided at 25")
    print("V3 (at most 1 bit):",[(k,f"v4 {100*r['err']['v4']:+.1f} K0 {100*r['err']['K0']:+.1f}") for k,r in A.items() if r["kind"][0] in "npmg" and not re.match(r"g\d",r["kind"]) or r["kind"].startswith("rdel")])
    print("V4: v4 nearer than the train assembly on",[k for k,r in A.items() if r["scored"] and not r["seen"] and abs(r["err"]["v4"])<abs(r["err"]["train"])],"of",len(U))
    print("V5/V6:"); 
    for r in U:
        t,p=r["t"],r["p"]; N=len(t["GR"]); k0=2*((N//2)//3); Q=t["GR"][k0:]; EF=Q[:,2]; m=np.nansum(Q[:,0]/EF); pr=p["EI"][k0:].sum(1); v=np.nansum(pr/p["EF"][k0:]); bl=t["BL"][(N//2)//3:]; print("  ",r["model"],r["kind"],f"I energy pred/meas {v/m:.2f}","in" if 1/1.5<=v/m<=1.5 else "OUT",f"| block grain {bl[:,8].sum()/bl[:,4].sum():.2f} | sign joint-S' {'+' if r['joint']>r['S'] else '-'} v4 {'+' if r['pred']['v4']>r['S'] else '-'}","right" if (r["joint"]>r["S"])==(r["pred"]["v4"]>r["S"]) else "WRONG",f"se of (joint/S'-1) {100*jk(r['t']['joint'],r['p']['Sp'][0])[1]:.1f} pts, value {100*(r['joint']/r['S']-1):+.1f}")
    print("D1:")
    for m in "qsl":
        for nm,pt in (("rounding",r"r\d"),("GPTQ independent",r"g\di0"),("GPTQ sequential",r"g\ds0"),("GPTQ independent, seed 1",r"g\di1"),("GPTQ sequential, seed 1",r"g\ds1")):
            z=sorted((r["S"],r["joint"]/r["S"]) for r in A.values() if r["model"]==m and re.match(pt,r["kind"]))
            if len(z)>1: a=np.array(z); i=np.interp(np.log(.1),np.log(a[:,0]),a[:,1]); print("  ",m,nm,"(S', joint/S'):",[(round(x,3),round(y,2)) for x,y in z],"-> at .1:",round(float(i),2) if a[0,0]<=.1<=a[-1,0] else "not bracketed")
