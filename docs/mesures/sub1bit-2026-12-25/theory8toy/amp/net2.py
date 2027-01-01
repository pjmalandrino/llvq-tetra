# net.py name key=val ... ; trains nets/<name>.pt. resumes if killed. keys: L d norm src tied steps rank
import os,sys,math,time,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(2); HERE=os.path.dirname(os.path.abspath(__file__)); V,T=int(os.environ.get('VOC','256')),64
DEF=dict(L=6,d=64,norm='pre',src='soft',tied=0,steps=2000,rank=16,seed=0,B=32)
def cfg(args):
    c=dict(DEF); 
    for a in args: k,v=a.split('='); c[k]=type(DEF[k])(v)
    return c
class Src:
    def __init__(s,c):
        g=torch.Generator().manual_seed(123); r=c['rank']; s.kind=c['src']; s.b=-torch.log(torch.arange(1,V+1.)+2.7); E=torch.randn(V,r,generator=g)
        f=lambda n,a:(torch.randn(n,r,generator=g)@E.T)*a/r**.5
        s.M1=f(V,1.5); s.M2=f(V,1.3); s.K=f(24,1.3)
        s.tau=torch.ones(V)
        if s.kind in('rich','combo'): s.M1*=2.; s.M2*=1.7; s.K*=1.7
        if s.kind=='combo': s.tau=torch.tensor([1.,1.,1.,6.,6.]).repeat(V//5+1)[:V][torch.randperm(V,generator=g)]
        if s.kind=='sharp': s.tau=torch.tensor([1.,1.,1.,8.,8.]).repeat(52)[:V][torch.randperm(V,generator=g)]   # two fifths of the previous tokens decide sharply
    def batch(s,B,gen):
        k=torch.randint(24,(B,),generator=gen); x=torch.zeros(B,T+1,dtype=torch.long); x[:,0]=torch.multinomial(torch.softmax(s.b,0),B,True,generator=gen)
        per=torch.randint(8,25,(B,),generator=gen)
        for t in range(1,T+1):
            l=s.b+s.M1[x[:,t-1]]+s.K[k]
            if s.kind=='lag': l=s.b+.5*s.M1[x[:,t-1]]+(1.6*s.M2[x[:,t-8]] if t>=8 else 0)+.5*s.K[k]
            elif t>1: l=l+s.M2[x[:,t-2]]
            l=l*s.tau[x[:,t-1]][:,None]
            y=torch.multinomial(torch.softmax(l,1),1,generator=gen)[:,0]
            if s.kind=='copy':
                src=x[torch.arange(B),(t-per).clamp_min(0)]; y=torch.where((t>=per)&(torch.rand(B,generator=gen)<.95),src,y)
            x[:,t]=y
        return x
class RMS(nn.Module):
    def __init__(s,d): super().__init__(); s.g=nn.Parameter(torch.ones(d))
    def forward(s,x): return s.g*x/(x.pow(2).mean(-1,keepdim=True)+1e-6).sqrt()
class Att(nn.Module):
    def __init__(s,d): super().__init__(); s.q,s.k,s.v,s.o=(nn.Linear(d,d,False) for _ in range(4))
    def forward(s,x):
        B,L,D=x.shape; h=lambda y:y.view(B,L,4,-1).transpose(1,2); y=F.scaled_dot_product_attention(h(s.q(x)),h(s.k(x)),h(s.v(x)),is_causal=True); return s.o(y.transpose(1,2).reshape(B,L,D))
class Mlp(nn.Module):
    def __init__(s,d): super().__init__(); s.up=nn.Linear(d,4*d,False); s.dn=nn.Linear(4*d,d,False)
    def forward(s,x): return s.dn(F.gelu(s.up(x)))
class Net(nn.Module):
    def __init__(s,c):
        super().__init__(); d=c['d']; s.c=c; s.e=nn.Embedding(V,d); nn.init.normal_(s.e.weight,std=.05 if not c['tied'] else .1); s.pos=nn.Parameter(torch.randn(T,d)*.02)
        s.f=nn.ModuleList(sum([[Att(d),Mlp(d)] for _ in range(c['L'])],[])); s.n=nn.ModuleList([RMS(d) if c['norm']!='none' or i==2*c['L'] else nn.Identity() for i in range(2*c['L']+1)])
        s.u=nn.Linear(d,V,True)
        for i in range(2*c['L']): m=s.f[i].o if i%2==0 else s.f[i].dn; m.weight.data*=(2*c['L'])**-.5*1.4
        if c['tied']: s.u.weight=s.e.weight
    def start(s,x): return s.e(x)+s.pos[:x.shape[1]]
    def g(s,i,h): return s.f[i](h if s.c['norm']=='post' else s.n[i](h))         # fresh output of group i
    def add(s,i,h,y): h=h+y; return s.n[i](h) if s.c['norm']=='post' else h
    def fin(s,h): return s.n[-1](h)
    def forward(s,x):
        h=s.start(x)
        for i in range(len(s.f)): h=s.add(i,h,s.g(i,h))
        return s.u(s.fin(h))
def load(name):
    d=torch.load(f'{HERE}/nets/{name}.pt'); n=Net(d['c']); n.load_state_dict(d['m']); return n,d['c'],d
if __name__=='__main__':
    name=sys.argv[1]; c=cfg(sys.argv[2:]); os.makedirs(HERE+'/nets',exist_ok=True); torch.manual_seed(c['seed']); src=Src(c); gen=torch.Generator().manual_seed(1000+c['seed']); t0=time.time()
    net=Net(c); lr0=2e-3 if c['L']<20 else 1.5e-3; ps=net.parameters(); opt=torch.optim.AdamW(net.parameters(),lr=lr0,weight_decay=.05,betas=(.9,.98)); i0=0; P=f'{HERE}/nets/{name}.part'
    if os.path.exists(P): d=torch.load(P); net.load_state_dict(d['m']); opt.load_state_dict(d['o']); i0=d['i']; gen.manual_seed(2000+i0)
    pool=src.batch(30000,gen); val=src.batch(300,torch.Generator().manual_seed(7))
    for i in range(i0,c['steps']):
        for q in opt.param_groups: q['lr']=lr0*min(1,(i+1)/200)*.5*(1+math.cos(math.pi*i/c['steps']))
        x=pool[torch.randint(len(pool),(c['B'],),generator=gen)]; loss=F.cross_entropy(net(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        if time.time()-t0>510: torch.save(dict(m=net.state_dict(),o=opt.state_dict(),i=i+1),P); print(name,'part',i+1,flush=True); sys.exit(3)
    with torch.no_grad(): o=net(val[:,:-1]); v=F.cross_entropy(o.reshape(-1,V),val[:,1:].reshape(-1)).item()
    torch.save(dict(c=c,m=net.state_dict(),val=v),f'{HERE}/nets/{name}.pt'); os.path.exists(P) and os.remove(P); print(name,c,'val %.4f'%v,'time %.0f'%(time.time()-t0),flush=True)
