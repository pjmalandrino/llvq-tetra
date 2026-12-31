"""PR 73. NumPy, lignes = observations. Dérivées exactes sauf diff_stencil.
Les normalisations et les poids reproduisent le banc CPU local, pas Qwen.
"""
from base import np,expit,norm,lp,fw,act,L,D,H,V,make
from itertools import product
from dataclasses import dataclass

def mean_dot(x,y):
    return np.mean(x*y,axis=-1,keepdims=True)
def score(x,y):
    return float(np.mean(np.sum(x*y,axis=-1)))

def layer_norm(h):
    r=(1e-5+mean_dot(h,h))**(-.5)
    n=h*r
    def j(x):
        return r*(x-n*mean_dot(n,x))
    def hess(x,y):
        a,b=mean_dot(x,n),mean_dot(y,n)
        return r*r*(n*(3*a*b-mean_dot(x,y))-y*a-x*b)
    return n,j,hess

def layer(h,U):
    n,j,k=layer_norm(h)
    a=n@U
    s=expit(a)
    d=s*(1+a*(1-s))
    d2=s*(1-s)*(2+a*(1-2*s))
    def jm(x): return d*(j(x)@U)
    def jt(v): return j((v*d)@U.T)
    def hm(x,y): return d*(k(x,y)@U)+d2*(j(x)@U)*(j(y)@U)
    return a*s,jm,jt,hm

def gates(quad):
    i,j,k,l=quad
    a,b=np.zeros((2,L))
    a[i],a[l],b[j],b[k]=1.,-1.,1.,-1.
    m=np.ones(L)
    m[list(quad)]=.5
    return m,a,b

def calibrate(M,delta,xcal,rng):
    U,W,B=M
    def fit(x,y):
        xx=x.T@x
        ridge=.001*np.trace(xx)/len(xx)
        return np.linalg.solve(xx+ridge*np.eye(D),x.T@y)
    val=[]; tan=[]; scalar=[]
    h=xcal
    for u,w,e in zip(U,W,delta):
        y,j,_,_=layer(h,u)
        z=j(rng.normal(size=h.shape))
        val.append(w@fit(y@w,y@e))
        tan.append(w@fit(z@w,z@e))
        scalar.append(w*(score(y@w,y@e)/score(y@w,y@w)))
        h=h+y@w
    return dict(value=np.stack(val),tangent=np.stack(tan),scalar=np.stack(scalar))

def compression(M,kind,rng):
    w=M[1]
    if kind=='mask':
        keep=np.ones((L,H,1))
        for m in keep: m[rng.choice(H,H//2,replace=False)]=0
        return (keep-1)*w
    if kind=='round':
        scale=np.max(abs(w),axis=1,keepdims=True)/3
        return scale*np.rint(w/scale)-w
    raise ValueError(kind)

@dataclass
class Game:
    M: list
    x: np.ndarray
    de: np.ndarray
    bias: np.ndarray = None
    def __post_init__(self):
        self.U,self.W,self.B=self.M
        if self.bias is None:self.bias=np.zeros((L,1,D))
        self.logp=lp(fw(self.x,self.M))
        self.p=np.exp(self.logp)

    def approximate(self,repl):
        _,st=fw(self.x,self.M,save=True)
        return Game(self.M,self.x,repl,np.stack([st[i][1]@(self.de[i]-repl[i])+self.bias[i] for i in range(L)]))

    def forward(self,g,mode='FULL',anchor=None):
        """Les deux gels T et F de la PR. anchor=(g0,cache) avec cache obtenu par FULL."""
        cache=[]; h=self.x
        for i,(u,w,e) in enumerate(zip(self.U,self.W,self.de)):
            y=act(h,u); jump=y@e+self.bias[i]
            cache.append((h,jump))
            add=g[i]*jump
            if mode=='T':
                g0,rc=anchor
                add=g0[i]*jump+(g[i]-g0[i])*rc[i][1]
            elif mode=='F':
                add=g[i]*anchor[1][i][1]
            elif mode!='FULL': raise ValueError(mode)
            h=h+y@w+add
        return norm(h)@self.B,cache,h

    def kl(self,z):
        return score(self.p,self.logp-lp(z))

    def split(self,g,a,b,local=None,details=False):
        """G, D et K exacts par tangentes. local agit uniquement sur la source de D."""
        h=self.x; x,y,d,k=np.zeros((4,*h.shape)); tr=[]
        for i,(u,w,e) in enumerate(zip(self.U,self.W,self.de)):
            act0,j,jt,h2=layer(h,u)
            w0=w+g[i]*e
            dx,dy=j(x),j(y)
            inj=act0@e+self.bias[i]
            src=a[i]*dy+b[i]*dx
            if local or details:tr.append((w0,jt,src))
            d=d+j(d)@w0+src@e
            k=k+(j(k)+h2(x,y))@w0
            x=x+dx@w0+a[i]*inj
            y=y+dy@w0+b[i]*inj
            h=h+act0@w0+g[i]*self.bias[i]
        n,j,h2=layer_norm(h)
        z=n@self.B; q=np.exp(lp(z)); r=q-self.p
        zu,zv=j(x)@self.B,j(y)@self.B
        zd=j(d)@self.B; zk=(j(k)+h2(x,y))@self.B
        out=dict(G=score(q*(zu-(q*zu).sum(-1,keepdims=True)),zv),D=score(r,zd),K=score(r,zk))
        if local or details:
            lam=j(r@self.B.T); contrib=np.zeros(L)
            for name in local or {}:out[name]=0.
            for i in reversed(range(L)):
                w0,jt,src=tr[i]
                contrib[i]=score(lam,src@self.de[i])
                for name,es in (local or {}).items():
                    out[name]+=score(lam,src@es[i])
                lam=lam+jt(lam@w0.T)
            assert abs(sum(contrib)-out['D'])<1e-11
            if details:return out,(z,zu,zv,zd,zk,contrib)
        return out

    def product_first_order(self,g,v):
        """Un produit (G+D)v sans dérivées secondes. Gv et Dv sont séparés ici pour les tests."""
        h=self.x; x=np.zeros_like(h); state=[]
        for i,(u,w,e) in enumerate(zip(self.U,self.W,self.de)):
            f,j,jt,_=layer(h,u); w0=w+g[i]*e
            ex=f@e+self.bias[i]; dx=j(x)
            state.append((ex,w0,e,jt,dx@e))
            h=h+f@w0+g[i]*self.bias[i]
            x=x+dx@w0+v[i]*ex
        n,j,_=layer_norm(h)
        z=n@self.B; q=np.exp(lp(z)); zv=j(x)@self.B
        lam=j((q-self.p)@self.B.T)
        mu=j((q*(zv-(q*zv).sum(-1,keepdims=True)))@self.B.T)
        nu=np.zeros_like(lam)
        gv,dv=np.zeros((2,L))
        for i in reversed(range(L)):
            ex,w0,e,jt,dx=state[i]
            gv[i]=score(mu,ex)
            dv[i]=score(nu,ex)+score(lam,dx)
            mu=mu+jt(mu@w0.T)
            nu=nu+jt(nu@w0.T+v[i]*(lam@e.T))
            lam=lam+jt(lam@w0.T)
        return gv,dv

    def four(self,m,a,b,width=1.,details=False):
        """Quatre coins, moyenne des probabilités, transport linéarisé aux états moyens.
        Chaque terme est divisé par width² (width=1 par défaut)."""
        vals=[]; signs=list(product([-1.,1.],repeat=2))
        for s,t in signs: vals.append(self.forward(m+width*(s*a+t*b)/2))
        zs=np.stack([z for z,_,_ in vals]); ls=lp(zs)
        qb=np.mean(np.exp(ls),axis=0)
        def delta(arr):
            return arr[0]-arr[1]-arr[2]+arr[3]
        c=-score(self.p,delta(ls))
        ge=-score(qb,delta(ls))
        ne=score(qb-self.p,delta(zs))
        assert abs(c-ge-ne)<1e-12
        if not details:return c/width**2
        d,k=np.zeros((2,*self.x.shape))
        for i,(u,w,e) in enumerate(zip(self.U,self.W,self.de)):
            hh=np.stack([r[i][0] for _,r,_ in vals]); ee=np.stack([r[i][1] for _,r,_ in vals])
            w0=w+m[i]*e
            _,j,_,_=layer(hh.mean(0),u)
            source=width*.5*sum((a[i]*t+b[i]*s)*ev for (s,t),ev in zip(signs,ee))
            d=d+j(d)@w0+source
            k=k+(j(k)+delta(act(hh,u))-j(delta(hh)))@w0
        hlast=np.stack([h for _,_,h in vals])
        _,j,_=layer_norm(hlast.mean(0))
        de=score(qb-self.p,j(d)@self.B)
        ke=score(qb-self.p,(j(k)+delta(norm(hlast))-j(delta(hlast)))@self.B)
        assert abs(de+ke-ne)<1e-12
        return np.array([c,ge,de,ke])/width**2

    def diff_stencil(self,g,a,b,step):
        z,cache,_=self.forward(g)
        out={}
        for mode in ('FULL','T','F'):
            zpp,zpm,zmp,zmm=[self.forward(g+step*(s*a+t*b),mode,(g,cache))[0]
                            for s,t in product([1.,-1.],repeat=2)]
            out[mode]=np.stack([(zpp+zpm-zmp-zmm)/(4*step),(zpp-zpm+zmp-zmm)/(4*step),
                               (zpp-zpm-zmp+zmm)/(4*step**2)])
        return out

def integral(game,m,a,b,local=None,order=2):
    rw,ww=np.polynomial.legendre.leggauss(order); total={}
    for x,p in zip(rw,ww):
        for y,q in zip(rw,ww):
            for name,val in game.split(m+x*a/2+y*b/2,a,b,local).items():
                total[name]=total.get(name,0.)+p*q*val/4
    return total
