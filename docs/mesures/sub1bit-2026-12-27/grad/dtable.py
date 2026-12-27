import torch
R=torch.load("blind1.pt",weights_only=False); f=open("AK.csv","w"); f.write("k,block,group,t,slope_even,A_k\n")
for r in R: s=r["slope"]["r3"]["even"]; f.write(f"{r['k']},{r['k']//2},{'MLP' if r['k']%2 else 'attention'},{r['t']:.8g},{s:.8g},{-s/r['t']:.8g}\n")
