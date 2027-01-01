"""Read-only recomputation: excesses, map sums, level rule, null predictors."""
import csv, re, math, os, itertools
R=os.path.expanduser('~/llvq-sub1bit-runs/')
def ex(log):
    t=open(R+log).read()
    m=re.findall(r'perplexity ([\d.]+) -> ([\d.]+) on 20 windows \(FP ([\d.]+)\)',t)
    if m: b,a,f=map(float,m[-1]); return math.log(b/f),math.log(a/f)
    m=re.findall(r'perplexity ([\d.]+) on 20 windows \(FP ([\d.]+)\)',t); a,f=map(float,m[-1]); return (math.log(a/f),)
def rd(p): return {(int(r["block"]),r["group"],r["candidate"],r["kind"]):float(r["kl"]) for r in csv.DictReader(open(R+p))}
def S(full,first,mc="neurons",rest=True):
    a=rd(full); f=rd(first) if first and rest else {}
    n=max(k[0] for k in a)+1
    g=lambda L,G,c: f.get((L,G,c,"coded"),a[(L,G,c,"coded")])
    v=[g(L,"mlp",mc) for L in range(n)]+[g(L,"attn","product") for L in range(n)]
    return sum(v), g(0,"attn","product"), max(v)
print("== logs")
for l in ["Z0P_Q06_b1.0","Z0_Q06_b1.0","Z0G_Q06_b1.0_g512","Z0G_Q17_b1.0_g512","Z0G_Q17_b1.0_g512k","Z0G_Pleias-350m-Preview_b1.0_g512","CR_b1.0_s0_g512","FL_ALL1_s0_g512","FL_S3_s0_g512","FL_MID_s0_g512","FL_S2_s0_g512","ideas/sink/SK_s0_g512","ideas/sink/SK_s1_g512","CR_b0.5_s0_g512","CR_b0.75_s0_g512","CR_b1.5_s0_g512","CR_b2.0_s0_g512"]:
    try: e=ex(l+".log"); print(l,*["%.4f"%x for x in e], "ratio %.4f"%(e[-1]/e[0]) if len(e)>1 else "")
    except Exception as x: print(l,"ERR",x)
m17="carto/Qwen3-1.7B-Base@ea980cb0/map.csv"
P={ "Q06 1.0":("carto/Qwen3-0.6B-Base@da87bfb6/map.csv","crible/q06-bpw1.0-first-restored/map.csv","Z0_Q06_b1.0"),
 "Q17 1.0":(m17,"carto/first3-q17-first-restored/map.csv","Z0G_Q17_b1.0"),
 "SM 1.0":("cuda_port/maps/smol/full/map.csv","cuda_port/maps/smol/first/map.csv","Z0_SM_b1.0"),
 "Ll 1.0":("cuda_port/maps/llama/full/map.csv","cuda_port/maps/llama/first/map.csv",1.391),
 "Pl 1.0":("carto/pleias-350m/Pleias-350m-Preview@f175e52d/map.csv","carto/pleias-350m/Pleias-350m-Preview@f175e52d-first-restored/map.csv","Z0G_Pleias-350m-Preview_b1.0"),
 **{f"Q06 {b}":(f"crible/q06-bpw{b}/map.csv",f"crible/q06-bpw{b}-first-restored/map.csv",f"Z0_Q06_b{b}") for b in ("0.5","0.75","1.5")}}
print("== level rule"); D={}
for k,(a,f,z) in P.items():
    try:
        s,a0,mx=S(a,f); su,a0u,_=S(a,f,rest=False); z=z if isinstance(z,float) else ex(z+".log")[0]
        D[k]=(s,a0,z); print(f"{k}: S {s:.4f} (unrestored {su:.4f}) A0 {a0:.4f} max {mx:.3f} Z0 {z:.4f} rule {.94*(s-a0):.4f} err {z/(.94*(s-a0))-1:+.1%}  Z0/S {z/s:.3f} Z0/(S-A0) {z/(s-a0):.3f}")
    except Exception as x: print(k,"ERR",repr(x))
print("SM other rates from theory4a rule: 0.5 %+.1f%% 0.75 %+.1f%% 1.5 %+.1f%%"%tuple(100*(ex(f"Z0_SM_b{b}.log")[0]/r-1) for b,r in (("0.5",2.93),("0.75",1.904),("1.5",.830))))
print("== products container, 0.6B 1.0")
for f in ("crible/q06-bpw1.0-first-restored/map.csv","carto/first3-q06-first-restored/map.csv"):
  try:
    s,a0,mx=S(P["Q06 1.0"][0],f,"product"); z=ex("Z0P_Q06_b1.0.log")[0]
    print(f,f"S {s:.4f} A0 {a0:.4f} max {mx:.3f} rule {.94*(s-a0):.4f} Z0 {z:.4f} err {z/(.94*(s-a0))-1:+.1%}")
  except Exception as x: print(f,repr(x))
print("== nulls at 1.0: leave-one-model-out")
one=[k for k in D if k.endswith("1.0")]
fin={"Q06 1.0":ex("Z0G_Q06_b1.0_g512.log")[1],"Q17 1.0":ex("Z0G_Q17_b1.0_g512.log")[1],"Ll 1.0":math.log(26.85/9.307),"SM 1.0":math.log(28.98/10.744),"Pl 1.0":ex("Z0G_Pleias-350m-Preview_b1.0_g512.log")[1]}
gm=lambda v: math.exp(sum(map(math.log,v))/len(v))
for k in one:
    o=[j for j in one if j!=k]; s,a0,z=D[k]
    c1=gm([D[j][2] for j in o]); c2=gm([D[j][2]/(D[j][0]-D[j][1]) for j in o])*(s-a0); c3=gm([D[j][2]/D[j][0] for j in o])*s
    f1=gm([fin[j] for j in o])
    print(f"{k}: Z0 {z:.3f} | mean of others {c1:.3f} ({z/c1-1:+.1%}) | c(S-A0) {c2:.3f} ({z/c2-1:+.1%}) | cS {c3:.3f} ({z/c3-1:+.1%}) || final {fin[k]:.3f} ratio {fin[k]/z:.3f} mean of others {f1:.3f} ({fin[k]/f1-1:+.1%})")
prev=["Q06 1.0","Q17 1.0","SM 1.0","Ll 1.0"]
print("Pleias from arithmetic mean of four earlier models: Z0 %.4f final %.4f"%(sum(D[k][2] for k in prev)/4,sum(fin[k] for k in prev)/4))
zp=D["Pl 1.0"][2]; rule=.94*(D["Pl 1.0"][0]-D["Pl 1.0"][1])
print("final via formula from the map alone %.4f err %+.1f%%; from Z0 %.4f"%(rule/(1.12+.18*rule),100*(fin["Pl 1.0"]/(rule/(1.12+.18*rule))-1),zp/(1.12+.18*zp)))
for k in one: z=D[k][2]; g=z/(1.12+.18*z); print(k,"formula given Z0 %.3f err %+.1f%% ; 0.72 err %+.1f%%"%(g,100*(fin[k]/g-1),100*(fin[k]/(.72*z)-1)))
