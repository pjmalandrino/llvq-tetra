"""Task 2 and 4. Each group's coded error alone, then all together: real error against NOISE of the same covariance (the same error taken from another position of the
same window, random sign), injected at the same site. Four fractions, each composed in ITS OWN frame: lamF (logit frame, unigram direction), lamT (logit frame, pure temperature: logits shrink),
lamS (final state around its mean, theory4b's), lamP (loading on the unigram direction of 2609.02959: shift of d'y/beta). usage: comp.py q|s|b"""
from an import *
w=sys.argv[1]; T=1024; X=[x[:T] for x in val(w,4)]; org=start(w); m=start(w); put(m,sorted(SPL[w].glob("*.coded.safetensors"))); n=len(org.layers); N=2*n; P=pe_(org,T); XX=torch.stack(X).to(DEV); g0=torch.Generator().manual_seed(0)
E=org.embed_tokens.weight.data; lu=unigram(w,len(E)); IX=torch.arange(1,T-1,4)
top=lu.topk(int(.7*len(lu))).indices; A_=E[top].double(); A_=A_-A_.mean(0); d_=torch.linalg.lstsq(A_,(lu[top]-lu[top].mean()).double()[:,None]).solution[:,0].float(); PR=d_/d_.square().sum()   # loading = <d, y>/|d|^2
def out(M,k,h):
    b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
H0=[org.embed_tokens(XX)]; e=[]
for k in range(N): o=out(org,k,H0[-1]); d=out(m,k,H0[-1])-o; d[:,0]=0; e.append(d); H0.append(H0[-1]+o)
def noise(d):
    r=int(torch.randint(100,T-100,(1,),generator=g0)); q=torch.roll(d[:,1:],r,1)*(torch.randint(0,2,(4,T-1,1),generator=g0)*2-1).to(d); z=torch.zeros_like(d); z[:,1:]=q; return z
fin=lambda h:org.norm(h)[:,IX].reshape(-1,h.shape[-1]); f=fin(H0[N]); y=XX[:,IX+1].reshape(-1).long(); c=f-f.mean(0); W=c.square().sum()
def rd(h):
    g=fin(h); L={k:0. for k in "KL ex quad uF uT vF vT aF aT Chat".split()}; n=len(f)
    for s in chunks(n,96):
        lp=(f[s]@E.T).log_softmax(-1); lq=(g[s]@E.T).log_softmax(-1); p=lp.exp(); r=p.sqrt(); cen=lambda x:(x-(p*x).sum(1,keepdim=True))*r
        L["KL"]+=float((p*(lp-lq)).sum()); L["ex"]+=float((lp-lq).gather(1,y[s,None]).sum()); L["Chat"]+=float((lq.exp()*(lq-lu)).sum()); er=cen(lq-lp); L["quad"]+=float(er.square().sum()/2)
        for t,d in (("F",cen(lu-lp)),("T",cen(-lp))): v=d.square().sum(1); a=(er*d).sum(1); L["u"+t]+=float(a.sum()); L["v"+t]+=float(v.sum()); L["a"+t]+=float((a*a/v).sum()/2)
    D=g-f; pi=float((D@PR).mean()); D=D-D.mean(0); return {**{k:v/n for k,v in L.items()},"lamF":L["uF"]/L["vF"],"lamT":L["uT"]/L["vT"],"lamS":float(-(D*c).sum()/W),"lamP":pi,"en":float(D.square().sum()/W)}
K="KL ex quad aF aT Chat lamF lamT lamS lamP en".split(); rows=[]; say(w,"start",len(y),"loading of the original",round(float((f@PR).mean()),3))
def tail(h,k):
    for j in range(k,N): h=h+out(org,j,h); h[:,0]=H0[j+1][:,0]
    return h
for k in range(N):
    for t,d in ((0,e[k]),(1,noise(e[k]))): s=rd(tail(H0[k+1]+d,k+1)); rows.append([k,t]+[s[x] for x in K])
A=np.array(rows,float); say("singles")
J={}
for nm,sel in (("all",(0,1)),("mlp",(1,)),("attn",(0,))):
    for t in (0,1):
        h=H0[0]
        for k in range(N):
            if k%2 not in sel: h=h+out(org,k,h)
            elif t==0: h=h+out(m,k,h)
            else: a=noise(e[k])*(h.norm(dim=-1,keepdim=True)/H0[k].norm(dim=-1,keepdim=True)); h=h+out(org,k,h)+a       # same RELATIVE size
            h=h.clone(); h[:,0]=H0[k+1][:,0]
        J[nm,t]=rd(h)
np.savez(f"comp_{w}.npz",A=A,K=K,J=np.array([[J[a,b][x] for x in K] for a in("all","mlp","attn") for b in(0,1)])); say("joints")
i={x:2+j for j,x in enumerate(K)}; pr=lambda x:1-np.prod(1-x)
for t in (0,1):
    B=A[A[:,1]==t]
    for nm,sel in (("all",slice(None)),("mlp",slice(1,None,2)),("attn",slice(0,None,2))):
        b=B[sel]; j=J[nm,t]; S=lambda x:b[:,i[x]].sum()
        print(f"{w} {('REAL','NOISE')[t]:5s} {nm:4s} KL S {S('KL'):.3f} E0 {j['KL']:.3f} ratio {j['KL']/S('KL'):.2f} | product -> joint: "+"; ".join(f"{x} {pr(b[:,i[x]]):.3f} -> {j[x]:.3f}" for x in ("lamF","lamT","lamS"))+f"; error energy over context energy: sum {S('en'):.3f} -> {j['en']:.3f}, lamS/energy {S('lamS')/S('en'):.2f} -> {j['lamS']/j['en']:.2f}; loading sum {S('lamP'):.3f} -> {j['lamP']:.3f} | share of quad, singles -> joint: unigram {S('aF')/S('quad'):.2f} -> {j['aF']/j['quad']:.2f}, temperature {S('aT')/S('quad'):.2f} -> {j['aT']/j['quad']:.2f}",flush=True)
