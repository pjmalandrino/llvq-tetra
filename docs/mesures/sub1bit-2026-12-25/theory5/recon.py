"""Tasks 1 and 3 on stored reconstructions. usage: recon.py q|s|b name=path ... (path: a recon directory, 'splice' = untrained splices, 'seqd' = splices + closed-form down)"""
from an import *
w=sys.argv[1]; m=start(w); X=val(w); st=int(os.environ.get("ST","8")); F0,O=states(m,X); f,y,wi,ix=flat(F0,X,st); E=m.embed_tokens.weight.data.clone(); lu=unigram(w,len(E)); FP=nll(f,y,E,lu,1,0); say("FP nll",FP,"ppl",np.exp(nll(*flat(F0,X,1)[:2],E,lu,1,0)))
for a in sys.argv[2:]:
    nm,p=a.split("="); m=start(w); o=None
    if p in("splice","seqd"):
        put(m,sorted(SPL[w].glob("*.coded.safetensors"))); o=O
        if p=="seqd": put(m,sorted((H/f"seqd_{w}").glob("*.safetensors")))
    else:
        p=Path(p).expanduser()
        if (p.parent/"sink").is_dir(): sink.load_sink(m,p.parent/"sink")
        sb.load_recon(m,p)
    G,_=states(m,X,o); assert torch.equal(m.embed_tokens.weight.data,E); g=G[:,ix].reshape(-1,G.shape[-1]); s=state(f,g,y,E,lu); full=nll(*flat(G,X,1)[:2],E,lu,1,0)
    say(w,nm,f"ppl {np.exp(full):.2f} | excess {s['ex']:.3f} KL {s['KL']:.3f} | C {s['Cy']:.3f} C^ {s['Chat']:.3f} C-C^ {s['Cy']-s['Chat']:.3f} G {s['G']:.3f} | quad {s['quad']:.3f} along/token {s['along']:.3f} V {s['den']:.3f} lamF {s['lamF']:.3f} | exact lam {s['lamX']:.3f} rest {s['rest']:.3f} L(lam)=KL-rest {s['KL']-s['rest']:.3f} | H {s['H']:.3f} Hq {s['Hq']:.3f}")
    np.savez(f'st_{w}_{nm}.npz',g=g.cpu().half().numpy(),f=f.cpu().half().numpy(),y=y.cpu().numpy(),w=wi.cpu().numpy())
    z=state(f,g,y,E,torch.zeros_like(lu)); say(f'   exact split, true KL: unigram path takes {1-s["rest"]/s["KL"]:.3f} (lam {s["lamX"]:.3f}); pure temperature path {1-z["rest"]/z["KL"]:.3f} (lam {z["lamX"]:.3f}, lamF {z["lamF"]:.3f})')
    q=spec(f,g,E,lu); say('   directions',DN); [say('      ',k,v) for k,v in q.items()]
    c,x=calib(f,g,y,E,lu,wi,FP); say("   excess after"," ".join(f"{k} {v:.4f} ({1-v/c['raw']:+.1%})" for k,v in c.items()),"| tau,beta",x)
