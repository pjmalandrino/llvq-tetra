import csv,numpy as np
from pathlib import Path
rd=lambda p:{(int(r["block"]),r["group"],r["candidate"],r["kind"]):r for r in csv.DictReader(open(p))}
pred={"0p5":(2.274,.661),"0p75":(1.593,.436),"1p5":(.610,.245)}; e0={"0p5":2.539,"0p75":1.784,"1p5":.801}; K={"0p5":2.33237,"0p75":1.75369,"1p5":.85501}
for b in pred:
    a,f=rd(f"smol_logs/map_{b}.csv"),rd(f"smol_logs/map_{b}-first-restored.csv"); g=lambda k:float((f.get(k) or a[k])["kl"])
    kinds={k[3] for k in a}; m=sum(g((L,"mlp","neurons","coded")) for L in range(32)); t=sum(g((L,"attn","product","coded")) for L in range(32)); bits=sum(int(a[L,g_,c,"coded"]["bits"]) for L in range(32) for g_,c in (("mlp","neurons"),("attn","product")))
    p=pred[b]; print(b,"kept",a[5,"mlp","neurons","coded"]["kept"],"rank",a[5,"attn","product","coded"]["rank"],f"S mlp {m:.3f} (pred {p[0]}, {p[0]/m-1:+.1%}) attn {t:.3f} (pred {p[1]}, {p[1]/t-1:+.1%}) total {m+t:.3f} (pred {sum(p):.3f}, {sum(p)/(m+t)-1:+.1%})",kinds,"bpw mlp",a[5,"mlp","neurons","coded"]["bpw"],"attn",a[5,"attn","product","coded"]["bpw"])
