"""Reads comp_*.npz: is one group's lambda_S its error energy at the end; KL per unit of energy, real against noise; law 4 from the two variables. usage: laws.py q s b"""
import numpy as np,sys
for w in sys.argv[1:]:
    z=np.load(f"comp_{w}.npz"); K=list(z["K"]); A=z["A"]; i={k:2+j for j,k in enumerate(K)}; sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
    for t in (0,1):
        B=A[A[:,1]==t]; g=lambda k:B[:,i[k]]; r=g("lamS")/g("en")
        print(w,("REAL","NOISE")[t],f"lamS/energy per group: median {np.median(r):.2f}, quartiles {np.quantile(r,[.25,.75]).round(2)}, spearman(lamS, energy) {sp(g('lamS'),g('en')):.2f} | spearman(lamF, KL) {sp(g('lamF'),g('KL')):.2f}, spearman(energy, KL) {sp(g('en'),g('KL')):.2f}; KL/energy median {np.median(g('KL')/g('en')):.2f} (attn {np.median((g('KL')/g('en'))[::2]):.2f} mlp {np.median((g('KL')/g('en'))[1::2]):.2f}) ; joint {z['J'][t][K.index('KL')]/z['J'][t][K.index('en')]:.2f}")
    R,N=A[A[:,1]==0],A[A[:,1]==1]; print("   real/noise at the same site energy: end energy",(R[:,i['en']].sum()/N[:,i['en']].sum()).round(2),"KL",(R[:,i['KL']].sum()/N[:,i['KL']].sum()).round(2),"median KL",np.median(R[:,i['KL']]/N[:,i['KL']]).round(2),"attn, mlp",[np.median((R[:,i['KL']]/N[:,i['KL']])[j::2]).round(2) for j in(0,1)]); k0=[0,1]; print("   block 0 attn, mlp: KL, lamF, lamS, energy",R[:2][:,[i[x] for x in("KL","lamF","lamS","en")]].round(3).tolist())
