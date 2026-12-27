"""Compact table of COMPOSE.md from table.csv."""
import csv,collections; T=[t for t in csv.DictReader(open("table.csv"))]; print(len(T),"factors")
f=lambda t:f"{float(t['S']):.2f} / {float(t['J']):.2f} / **{float(t['kappa']):.2f}**"
P=[t for t in T if t["klass"]=="seven kinds"]; M=["Qwen3-0.6B","Pleias-350m","SmolLM2-360M","Danube3-500m"]
print("| error | "+" | ".join(M)+" |\n|---|"+"---|"*4)
for a in dict.fromkeys(t["arm"] for t in P): print("| "+a+" | "+" | ".join(next((f(t) for t in P if t["arm"]==a and t["model"]==m),"-") for m in M)+" |")
print("\n| arm | sum / joint / factor |\n|---|---|")
for t in T:
    if t["klass"] in("ordinary","refit","random twin") or (t["klass"]=="4 windows, real"): print(f"| {t['model']}, {t['arm']}, {t['groups']} | {f(t)} |")
