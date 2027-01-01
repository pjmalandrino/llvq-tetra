"""Every composition factor on disk: joint / sum of singles. No model is run. Held-out arms are listed without their value unless 'open' is given. Writes table.csv"""
import numpy as np,json,re,sys,csv; from pathlib import Path
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); H=R/"theory9/compose/calc"; OPEN="open" in sys.argv; T=[]
NM=dict(q="Qwen3-0.6B",b="Qwen3-1.7B",p="Pleias-350m",s="SmolLM2-360M",d="Danube3-500m",l="Llama-3.2-1B")
def add(m,arm,groups,n,S,J,src,kind,held=False): T.append(dict(model=NM.get(m,m),arm=arm,groups=groups,n=n,S=S,J=J,kappa=J/S,source=src,klass=kind,held=held))
KD="neurons product rdelr gausr rdel gaus mirror".split(); LAB=dict(neurons="coded neurons 1b",product="coded products 1b",rdelr="half deleted, refit",gausr="weight noise, refit",rdel="half deleted",gaus="weight noise",mirror="mirror")
for m in "qpsd":                                                   # seven kinds, attention = coded products, block 0 attention original
    j=np.load(R/(f"theory7b/resp/jt_{m}.npz" if m!="d" else "synth/d/jt_d.npz")); s=np.load(R/(f"theory7b/resp/s1_{m}.npz" if m!="d" else "synth/d/s1_d.npz"))
    for k in KD:
        if k+"_all" not in j.files: continue
        ml=s["K_"+k][1::2]; at=s["at"][2::2]; add(m,LAB[k],"all",len(ml)+len(at),ml.sum()+at.sum(),float(j[k+"_all"]),"theory7b/resp" if m!="d" else "synth/d","seven kinds")
        if k+"_mlp" in j.files: add(m,LAB[k],"MLP",len(ml),ml.sum(),float(j[k+"_mlp"]),"theory7b/resp","seven kinds, MLP")
    f=R/f"theory7b/resp/pb_{m}.npz"
    if f.exists():
        z=np.load(f)
        for k in KD:
            if k+"_q" in z.files:
                for o,(J,S) in enumerate(z[k+"_q"]): add(m,LAB[k],f"1 block in 4, #{o}",2*len(ml)//4,S,J,"theory7b/resp pb","quarters")
for k,lab in (("rtn2","rounding 2 bits"),("rtn3","rounding 3 bits"),("rtn4","rounding 4 bits"),("gptqh8","GPTQ 3b MLP + rounding 3b attention")):
    s=float(np.load(R/f"synth2/d/pred_T_{k}.npz")["S"]); add("q",lab,"all",55,s,float(np.load(R/f"synth2/d/true_T_{k}.npz")["joint"]),"synth2/d","ordinary")
z=np.load(R/"langs/exp/adj_q_neurons_half.npz"); g=np.array([k for k in range(56) if (k//2)%2==0 and k]); 
for w,m,c in (("Q06","q",("seq_neurons","seq_product","own_neurons","own_product","half_product")),("PLE","p",("seq_neurons","seq_product","half_product"))):
    for a in c:
        z=np.load(R/f"theory7a/singles_{w}_{a}.npz"); S=z["mlp"][:,0].sum()+z["att"][1:,0].sum(); lab={"seq":"sequential refit (damaged stream)","own":"refit on the original stream","half":"sequential refit, half the columns"}[a[:-8]]+", "+a[-7:]
        add(m,lab,"all",len(z["mlp"])*2-1,S,z["joint"][0],"theory7a","refit",held=(w=="PLE" and a=="half_product"))
for m,fs,lg in (("q",["theory6/split_q_0"],"theory6/split_q.log"),("s",["theory6/split_s_0"],"theory6/split_s.log"),("b",["theory6/split_b_0","theory6/split_b_1"],"theory6/split_b0.log"),("p",["theory8toy/real/split_p_0"],"theory8toy/real/split_p.log"),("p",["theory8toy/real/split_x_0"],"theory8toy/real/split_x.log"),("l",["theory8toy/real/split_l_0"],"theory8toy/real/split_l.log")):
    A=np.concatenate([np.load(R/(f+".npy")) for f in fs]); J={(a,b):float(c) for a,b,c in re.findall(r"JOINT (\w+)\s+(\w+)\s+KL ([\d.]+)",(R/lg).read_text())}
    for v,nm in ((0,"real"),(1,"flip"),(3,"moved")):
        B=A[A[:,1]==v]; k=B[:,0].astype(int); o=np.argsort(k); k,s=k[o],B[o,4]
        if len(k)!=k.max()+1: print("incomplete",m,nm,len(k)); continue
        for sel,x in (("all",k>=0),("mlp",k%2==1),("attn",k%2==0)):
            add(m,{"split_x":"coded products 1b"}.get(fs[0][-9:-2],"coded neurons 1b")+{"real":"","flip":", signs drawn","moved":", moved"}[nm],{"all":"all, block 0 attention included","mlp":"MLP","attn":"attention, block 0 included"}[sel],int(x.sum()),s[x].sum(),J[sel,nm],fs[0],"4 windows, "+nm,held=(m=="b"))
for f,m in (("res_q_a","q"),("res_q_om","q"),("res_p_bl","p"),("res_s_bl","s")):
    for r in json.load(open(R/f"absorb/{f}.json")):
        if r["gate"]=="none" and r["kind"]!="moved": continue
        for g,S in (("all",r["S"]),("mlp",r["Sm"]),("attn",r["S"]-r["Sm"])): add(m,f"{r['kind']}, {r['gate']} positions" ,{"all":"all","mlp":"MLP","attn":"attention"}[g],0,S,r["KJ"][g],"absorb/"+f,"position-gated")
for a,l in (("G_del_0.3","deletion"),("G_noise_0.3","noise"),("S_noise_0.02","noise")):
    z=np.load(R/f"randvs/twin_q_{a}.npz"); add("0.6B random twin "+a[0],l,"all",55,z["s"].sum(),float(z["jt"]),"randvs","random twin")
for k in ("rtn2","rtn3","rtn4"):
    f=R/f"synth2/d/true_G_{k}.npz"
    if f.exists(): add("0.6B random twin G","rounding "+k[3:]+" bits","all",55,float(np.load(R/f"synth2/d/pred_G_{k}.npz")["S"]),float(np.load(f)["joint"]),"synth2/d","random twin")
for a in ("rtn4","rtn3"):
    f=H/f"prtn_{a}.npz"
    if f.exists() and "joint" in np.load(f): z=np.load(f); add("p",f"rounding {a[3:]} bits (this note, 4 train windows)","all",51,z["s"].sum(),z["joint"].mean(),"theory9/compose","ordinary")
KL_={"rtn3":"rounding 3 bits","rtn3k":"rounding 3 bits, key of 0 exact","rtn4":"rounding 4 bits","rtn4k":"rounding 4 bits, key of 0 exact","gptqa8":"GPTQ 3 bits everywhere","gptqa8k":"GPTQ 3 bits, key of 0 exact","gptqw8":"GPTQ 3 bits, k and v weighted at 0"}
for a,l in KL_.items():
    f=H/f"key_{a}.npz"
    if f.exists() and "joint" in np.load(f): z=np.load(f); add("q",l+" (this note, 4 train windows)","all",55,z["s"].sum(),z["joint"].mean(),"theory9/compose","ordinary")
if __name__=="__main__":
    with open(H/"table.csv","w") as f:
        w=csv.DictWriter(f,T[0].keys()); w.writeheader(); [w.writerow(t if OPEN or not t["held"] else {**t,"J":"held","kappa":"held"}) for t in T]
    for t in T:
        if t["klass"]!="quarters": print(f"{t['model']:22s} {t['arm']:46s} {t['groups']:32s} n {t['n']:3d} S {t['S']:7.3f} "+("HELD" if t["held"] and not OPEN else f"joint {t['J']:7.3f} factor {t['kappa']:.2f}")+f"  {t['source']}")
    q=[t for t in T if t["klass"]=="quarters"]
    for m in ("Qwen3-0.6B","Pleias-350m","SmolLM2-360M"):
        for k in KD: x=[t["kappa"] for t in q if t["model"]==m and t["arm"]==LAB[k]]; x and print("quarters",m,LAB[k],"mean S",round(np.mean([t["S"] for t in q if t["model"]==m and t["arm"]==LAB[k]]),3),"factor",round(np.mean(x),2),"range",round(min(x),2),round(max(x),2))
