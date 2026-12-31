"""Held-out windows for the choice made on windows 0-3: price windows 4-7. Adds HANDREP: HAND's own codes with the same repair condition imposed on the PREDICTED stream."""
import sys; sys.argv=["lr.py","16","8"]
from lr import *
W={"ISO":I,"HAND":H}; A={}; TMP=os.environ.get("TMPDIR","/tmp")
A["HAND"],_,_=fit(H,False); say("maps HAND"); A["HANDREP"],W["HANDREP"],rec=fit(H,True); say("maps HANDREP"); A["REP"],W["REP"],_=fit(I,True); say("maps REP")
out={"rec_handrep":np.array([(L,t=="down",a,b) for L,t,a,b in rec])}
for n,what,win in [("HANDREP","LR",range(0,8)),("HAND","LR",range(4,8)),("REP","LR",range(4,8)),("ISO","REAL",range(4,8))]:
    K_,V_=[],[]
    for i in win:
        k,v,_=(predict(W[n],A[n],i) if what=="LR" else real(W[n],i)); K_.append(k); V_.append(v)
    out[f"{n}_{what}_K"],out[f"{n}_{what}_V"]=np.array(K_),np.stack(V_,-1); np.savez(OUTD/"lr2.npz",**out); say(n,what,list(win),np.round(K_,4),"mean %.4f"%np.mean(K_))
