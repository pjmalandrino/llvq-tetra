"""As theory5/recon.py, states only, written here, at ALL positions subsampled by ST. usage: recon6.py w name=path.."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w=sys.argv[1]; m=start(w); X=val(w); st=int(os.environ.get("ST","2")); F0,O=states(m,X); f,y,wi,ix=flat(F0,X,st); E=m.embed_tokens.weight.data.clone(); D={"f":f.half().numpy(),"y":y.numpy(),"w":wi.numpy(),"ix":ix.numpy()}; np.savez(R/f"theory6/fin_{w}.npz",**D); say("orig")
for a in sys.argv[2:]:
    nm,p=a.split("="); m=start(w); o=None
    if p in("splice","seqd"):
        put(m,sorted(SPL[w].glob("*.coded.safetensors"))); o=O
        if p=="seqd": put(m,sorted((H/f"seqd_{w}").glob("*.safetensors")))
    else:
        p=Path(p).expanduser()
        if (p.parent/"sink").is_dir(): sink.load_sink(m,p.parent/"sink")
        sb.load_recon(m,p)
    G,_=states(m,X,o); np.savez(R/f"theory6/fin_{w}_{nm}.npz",g=G[:,ix].reshape(-1,G.shape[-1]).half().numpy()); say(nm)
