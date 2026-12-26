# tiny trained transformer on a log-linear synthetic source. usage: toyT.py seed steps
import torch,math,sys,time,os
import torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
V,T,DM,NL,NH,MM=256,48,96,6,4,384
class Src:
    def __init__(s,seed=123):
        g=torch.Generator().manual_seed(seed); r=16
        s.b=-1.0*torch.log(torch.arange(1,V+1.)+2.7)
        E=torch.randn(V,r,generator=g)
        f=lambda n,a:(torch.randn(n,r,generator=g)@E.T)*a/r**.5
        s.M1=f(V,1.5); s.M2=f(V,1.3); s.K=f(24,1.3); s.g=g
    def batch(s,B,gen):
        k=torch.randint(24,(B,),generator=gen); x=torch.zeros(B,T+1,dtype=torch.long)
        x[:,0]=torch.multinomial(torch.softmax(s.b,0),B,True,generator=gen)
        for t in range(1,T+1):
            l=s.b+s.M1[x[:,t-1]]+s.K[k]+(s.M2[x[:,t-2]] if t>1 else 0)
            x[:,t]=torch.multinomial(torch.softmax(l,1),1,generator=gen)[:,0]
        return x
class RMS(nn.Module):
    def __init__(s): super().__init__(); s.g=nn.Parameter(torch.ones(DM))
    def forward(s,x): return s.g*x/(x.pow(2).mean(-1,keepdim=True)+1e-6).sqrt()
class Att(nn.Module):
    def __init__(s):
        super().__init__(); s.q=nn.Linear(DM,DM,False); s.k=nn.Linear(DM,DM,False); s.v=nn.Linear(DM,DM,False); s.o=nn.Linear(DM,DM,False)
    def forward(s,x):
        B,L,_=x.shape; h=lambda y:y.view(B,L,NH,-1).transpose(1,2)
        y=F.scaled_dot_product_attention(h(s.q(x)),h(s.k(x)),h(s.v(x)),is_causal=True)
        return s.o(y.transpose(1,2).reshape(B,L,DM))
class Mlp(nn.Module):
    def __init__(s): super().__init__(); s.up=nn.Linear(DM,MM,False); s.dn=nn.Linear(MM,DM,False)
    def forward(s,x): return s.dn(F.gelu(s.up(x)))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(V,DM); s.pos=nn.Parameter(torch.randn(T,DM)*.02); nn.init.normal_(s.e.weight,std=.05)
        s.f=nn.ModuleList(sum([[Att(),Mlp()] for _ in range(NL)],[])); s.n=nn.ModuleList([RMS() for _ in range(2*NL+1)])
        s.u=nn.Linear(DM,V,True)
    def forward(s,x,hook=None):
        h=s.e(x)+s.pos[:x.shape[1]]
        for i,f in enumerate(s.f):
            y=f(s.n[i](h)); 
            if hook is not None: y=hook(i,h,y)
            h=h+y
        return s.u(s.n[-1](h))
if __name__=='__main__':
    seed,steps=int(sys.argv[1]),int(sys.argv[2]); torch.manual_seed(seed); src=Src(); gen=torch.Generator().manual_seed(1000+seed)
    net=Net(); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=.05,betas=(.9,.98)); t0=time.time()
    pool=src.batch(40000,gen); print('data',time.time()-t0,flush=True)
    val=src.batch(400,torch.Generator().manual_seed(7))
    for i in range(steps):
        for gg in opt.param_groups: gg['lr']=2e-3*min(1,i/200)*.5*(1+math.cos(math.pi*i/steps))
        x=pool[torch.randint(len(pool),(64,),generator=gen)]
        loss=F.cross_entropy(net(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        if i%500==0 or i==steps-1:
            with torch.no_grad(): v=F.cross_entropy(net(val[:,:-1]).reshape(-1,V),val[:,1:].reshape(-1)).item()
            print(i,round(loss.item(),4),'val',round(v,4),round(time.time()-t0),flush=True)
        if time.time()-t0>540: print('time stop',i); break
    # entropy floor of the source
    with torch.no_grad():
        torch.save(net.state_dict(),f'net{seed}.pt')
        k=None
