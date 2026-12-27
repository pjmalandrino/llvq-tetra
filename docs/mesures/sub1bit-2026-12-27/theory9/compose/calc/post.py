"""POST HOC (after key.py's joints). (a) factors of the MLP groups alone and of the attention groups alone. (b) share of each group's error that is the same vector at every token (bias), read on 4 calibration windows, relative to the stream norm. (c) joints with that bias removed from every group (constant times the stream norm, from the calibration windows). usage: post.py arms"""
from key import *; import key
Xb=train("q",0,4); hb=[n.m.embed_tokens(Xb)]
P0=n.P
for k in range(N): hb.append(hb[-1]+n.g(k,hb[-1]))
def asm(W,rk,sel,bias=None):
    h=n.H[0]
    for k in range(N):
        if k in sel: g=group(k,h,W[k],rk(k)); g=g if bias is None else g-bias[k]*h.norm(dim=-1,keepdim=True)
        else: g=n.g(k,h)
        h=h+g; h[:,0]=n.H[k+1][:,0]
    return n.klw(h).mean()
for arm in sys.argv[1:]:
    W=wts(arm); rk=lambda k:n.mod(k,"k").weight.data if arm.endswith("k") and k%2==0 else None; s=np.load(HERE/f"key_{arm}.npz")["s"]; J=float(np.load(HERE/f"key_{arm}.npz")["joint"].mean()); B={}; sh=np.zeros(N)
    for k in range(1,N):
        h=hb[k]; e=(group(k,h,W[k],rk(k))-(hb[k+1]-h))/h.norm(dim=-1,keepdim=True); e=e[:,1:].reshape(-1,e.shape[-1]); B[k]=e.mean(0); sh[k]=float(B[k].square().sum()/e.square().sum(-1).mean())
    M=set(range(1,N,2)); A=set(range(2,N,2)); jm,ja=asm(W,rk,M),asm(W,rk,A); jb=asm(W,rk,M|A,B)
    say("POST",arm,"all",round(s.sum(),3),round(J,3),"factor",round(J/s.sum(),2),"| MLP",round(s[1::2].sum(),3),round(jm,3),"factor",round(jm/s[1::2].sum(),2),"| attention",round(s[2::2].sum(),3),round(ja,3),"factor",round(ja/s[2::2].sum(),2),"| interaction all/(MLP+attention)",round(J/(jm+ja),2),"| bias share of the error, medians attention, MLP",round(np.median(sh[2::2]),3),round(np.median(sh[1::2]),3),"| joint with the bias removed",round(jb,3),f"({100*(jb/J-1):+.0f} %)")
