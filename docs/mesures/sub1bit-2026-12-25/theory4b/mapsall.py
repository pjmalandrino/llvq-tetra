import csv,glob,sys,numpy as np
sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory2"); from maps import M,rd,g,R
fl=lambda d:next(iter(glob.glob(str(R/f"cuda_port/maps/llama/{d}/**/map.csv"),recursive=True)),"")
M["ll","1.0"]=g(rd(fl("full")),rd(fl("first")),16)
if __name__=="__main__":
    for k,(m,a) in M.items(): print(k,"S %.3f mlp %.3f attn %.3f A0 %.3f M0 %.3f max %.3f"%(m.sum()+a.sum(),m.sum(),a.sum(),a[0],m[0],max(m.max(),a.max())),"last4 share %.2f"%((m[-4:].sum()+a[-4:].sum())/(m.sum()+a.sum())),"firstq share %.2f"%((m[:len(m)//4].sum()+a[:len(m)//4].sum())/(m.sum()+a.sum())))
