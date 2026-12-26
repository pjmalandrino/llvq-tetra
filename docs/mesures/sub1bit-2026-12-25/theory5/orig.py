"""Task 1, original models only: C = E KL(p||u), V, L(lambda). usage: orig.py q|s|b|l"""
from an import *
w=sys.argv[1]; m=start(w); X=val(w); F_,_=states(m,X); f,y,_,_=flat(F_,X,8); E=m.embed_tokens.weight.data; o=original(f,y,E,unigram(w,len(E))); np.savez(f"orig_{w}.npz",lam=LAM.numpy(),**o)
np.set_printoptions(precision=3,suppress=True,linewidth=220); say(w,len(y),{k:round(v,3) for k,v in o.items() if not hasattr(v,"shape")}); print(LAM.numpy()); print("L KL ",o["L"]); print("L lab",o["Ly"])
