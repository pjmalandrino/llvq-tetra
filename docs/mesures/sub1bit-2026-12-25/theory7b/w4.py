"""Witness 4: same signs as w1, sources frozen at their value on the original stream (no response to inherited error). CPU, set A and B."""
from w1 import *
A=Set(XA); B=Set(XB); D=groups(sorted(SPL[w].glob("*.coded.safetensors"))); load(D); a=np.load(OUT/"w1_minus.npz")["a"]; J=np.load(OUT/"w1_joint.npz"); rows=[]
for s in (A,B):
    for k in range(N): s.e[k]=(raw(m,k,s.H[k])-raw(org,k,s.H[k])).half()
def fz(s,am):
    h=s.H[0]
    for k in range(N): h=h+raw(org,k,h)+float(am[k])*s.e[k]; h[:,0]=s.H[k+1][:,0]
    return s.kl(fin(h))
say("start")
for q,e,r in zip(J["names"],J["signs"],J["rows"]):
    am=np.where(e>0,1.,a); x,y=fz(A,am),fz(B,am); rows.append([x[0],y[0],r[1],r[3],r[4]]); say(f"{q:9s} frozen A {x[0]:.4f} B {y[0]:.4f} | w1 A {r[1]:.4f} B {r[3]:.4f} | quad {r[4]:.3f} | A windows",np.round(x[1],3).tolist()); np.savez(OUT/"w4.npz",names=J["names"][:len(rows)],rows=rows)
