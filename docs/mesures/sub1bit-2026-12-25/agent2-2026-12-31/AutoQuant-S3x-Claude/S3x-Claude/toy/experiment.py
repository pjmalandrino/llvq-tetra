"""Étude CPU S3.x. Aucun poids de LLM. Notation de colonnes documentée dans la note."""
from base import D,H,L,make,lp,kl,fw,norm,act,np,expit
from itertools import permutations
import csv, sys, pathlib, multiprocessing as mp
from scipy.special import softmax

def design(h,u):
    n=norm(h)
    v=n@u
    g=expit(v)
    return g*v,(n,1/np.sqrt(1e-5+(h*h).mean(-1,keepdims=True)),u,g*(1+v*(1-g)))
def dn(x,n,r):
    return r*(x-n*(n*x).mean(-1,keepdims=True))
def push(x,cache):
    n,r,u,s=cache
    return (dn(x,n,r)@u)*s
def pull(x,cache):
    n,r,u,s=cache
    return dn((x*s)@u.T,n,r)
def read_grad(x):
    return norm(x),1/np.sqrt(1e-5+(x*x).mean(-1,keepdims=True))

def quant(w,mode):
    if mode=='float':return w
    step=np.maximum(abs(w).max(0),1e-14)/3
    return np.rint(w/step)*step
def ridge(A,y,w0,lam):
    return np.linalg.solve(A.T@A+lam*np.eye(len(w0)),A.T@y+lam*w0)
def patch(A,w,y,K,da,dy):
    return K@(da.swapaxes(-1,-2)@(y-A@w)+A.T@(dy-da@w))
def gate():
    rng=np.random.default_rng(1284)
    h,u,y,w0,x,dy=[rng.normal(size=s) for s in [(120,D),(D,22),(120,D),(22,D),(120,D),(120,D)]]
    lam=.9
    A,c=design(h,u)
    K=np.linalg.inv(A.T@A+lam*np.eye(len(w0)))
    w=ridge(A,y,w0,lam)
    da=push(x,c)
    test=rng.normal(size=A.shape)
    assert abs(np.sum(test*da)-np.sum(pull(test,c)*x))<1e-8
    dw=patch(A,w,y,K,da,dy)
    eps=1e-5
    def fn(t):
        a=act(h+t*x,u)
        return a@ridge(a,y+t*dy,w0,lam)
    pred=A@dw+da@w
    diff=np.linalg.norm((fn(eps)-fn(-eps))/(2*eps)-pred)/np.linalg.norm(pred)
    assert diff<1e-7
    return diff

HAND=np.ones(L,dtype=int)
pairs=list(permutations(range(L),2))
def move(i,j):
    a=HAND.copy()
    if i>=0: a[i]+=1
    if j>=0: a[j]-=1
    return a
choices=np.stack([move(-1,-1)]+[move(i,-1) for i in range(L)]+[move(-1,j) for j in range(L)]+[move(i,j) for i,j in pairs])
EX=1+2*L
assert (choices[EX:].sum(1)==L).all() and len(pairs)==56

class Bench:
    def __init__(self,M,cal,price,mode):
        self.M=M
        U,W,B=M
        self.mode=mode
        self.n=len(cal)
        self.x=np.vstack([cal,price])
        self.lp0=lp(fw(price,M))
        _,self.st=fw(self.x,M,save=True)
        self.opts=[]
        self.full=[]
        for i in range(L):
            h=self.st[i][0]
            a,cache=design(h,U[i])
            self.full.append(cache)
            strength=np.mean(a[:self.n]**2,axis=0)*np.sum(W[i]**2,axis=1)
            order=np.argsort(-strength)
            level=[]
            for size in [16,24,32]:
                keep=order[:size]
                u,w=U[i][:,keep],W[i][keep,:]
                A,c=design(h,u)
                fit=A[:self.n]
                t=(self.st[i+1][0]-h)[:self.n]
                lam=.01*np.sum(fit*fit)/size
                K=np.linalg.inv(fit.T@fit+lam*np.eye(size))
                ref=ridge(fit,t,w,lam)
                q=quant(ref,mode)
                e=A@q-(self.st[i+1][0]-h)
                level.append((u,w,lam,A,c,K,ref,q,e,t))
            self.opts.append(level)
    def isolated(self):
        # Chaque candidat local sur le flux propre, suite originale.
        out=np.zeros((L,3))
        for i in range(L):
            for m in range(3):
                h=self.st[i+1][0]+self.opts[i][m][8]
                out[i,m]=kl(self.lp0,fw(h[self.n:],self.M,i+1))
        return out
    def pred(self,policy):
        # Simulation du flux sur calibration et prix à partir des états propres.
        # 73 lignes = HAND, 16 altérations seules, 56 couples. Pas de HAND codé ici.
        d=np.zeros((len(choices),*self.x.shape))
        for i in range(L):
            for m in range(3):
                idx=np.where(choices[:,i]==m)[0]
                u,w,lam,A,c,K,ref,q,e,t=self.opts[i][m]
                x=d[idx]
                dA=push(x,c)
                response=dA@q if policy!='orig' else push(x,self.full[i])@self.M[1][i]
                out=x+e+response
                if policy!='fixed':
                    delta=patch(A[:self.n],ref,t,K,dA[:,:self.n],-x[:,:self.n])
                    out+=A@delta
                d[idx]=out
        z=norm(self.st[-1][0][None,self.n:]+d[:,self.n:])@self.M[-1]
        loss=kl(self.lp0,z)
        single=loss[1:EX].reshape(2,L)
        main=loss[EX:]-loss[0]
        summed=np.array([single[0,i]+single[1,j]-2*loss[0] for i,j in pairs])
        return main,summed,single[0]-loss[0],loss[0]
    def construct(self,choice):
        # Vérité. Les poids suivants sont recalculés à chaque choix, avec la cible de flux.
        h=self.x[:self.n]
        mods=[]
        for i,m in enumerate(choice):
            u,w,lam=self.opts[i][m][:3]
            a=act(h,u)
            target=self.st[i+1][0][:self.n]-h
            fit=quant(ridge(a,target,w,lam),self.mode)
            mods.append((u,fit))
            h=h+a@fit
        return mods
    def eval(self,mods,x,p,grad=False):
        h=x; path=[]
        for i,(u,w) in enumerate(mods):
            a,c=design(h,u)
            if grad: path.append((a@w-act(h,self.M[0][i])@self.M[1][i],c,w))
            h=h+a@w
        z=norm(h)@self.M[2]
        loss=kl(p,z)
        if not grad: return loss
        g=dn((softmax(z,axis=-1)-np.exp(p))@self.M[2].T,*read_grad(h))/len(h)
        slopes=np.zeros(L)
        for i in reversed(range(L)):
            diff,c,w=path[i]
            slopes[i]=(g*diff).sum()
            g=g+pull(g@w.T,c)
        return loss,slopes
    def baselines(self,mods,price):
        orig=self.M
        lh,s2=self.eval(mods,price,self.lp0,True)
        s4=np.zeros(L)
        for i in range(L):
            restore=mods.copy()
            restore[i]=orig[0][i],orig[1][i]
            s4[i]=lh-self.eval(restore,price,self.lp0)
        # Contrôle de la pente sur la première branche, reconstruction figée.
        def perturb(eps):
            a=mods.copy()
            u,w=a[0]
            a[0]=(np.hstack([u,orig[0][0]]),np.vstack([(1+eps)*w,-eps*orig[1][0]]))
            return self.eval(a,price,self.lp0)
        assert abs((perturb(1e-5)-perturb(-1e-5))/2e-5-s2[0])<1e-7
        return lh,s2,s4

def floor(v):
    assert np.median(v)>0
    return np.where(v>0,v,.01*np.median(v))

def worker(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    cal,price,test=[rng.normal(size=(size,D)) for size in (128,128,384)]
    qtest=lp(fw(test,net))
    items=[];group=[]
    for mode in ['round','float']:
        obj=Bench(net,cal,price,mode)
        s1=obj.isolated()
        pred={}
        for policy in ['fixed','orig','ridge']:
            pred[policy]=obj.pred(policy)
        scores={k:p[0] for k,p in pred.items()}
        scores['ridge_add']=pred['ridge'][1]
        # Le prédicteur est figé avant tout assemblage de HAND et accès aux mesures.
        ref=obj.construct(HAND)
        lhp,s2,s4=obj.baselines(ref,price)
        for label,s in [('S1',s1),('S2',s1*(floor(s2)/s1[:,1])[:,None]),('S4',s1*(floor(s4)/s1[:,1])[:,None])]:
            scores[label]=np.array([s[i,2]-s[i,1]+s[j,0]-s[j,1] for i,j in pairs])
        lh=obj.eval(ref,test,qtest)
        for n,(i,j) in enumerate(pairs):
            val=obj.eval(obj.construct(move(i,j)),test,qtest)
            items.append(dict(seed=seed,mode=mode,up=i,down=j,reference=lh,actual=val-lh,**{k:v[n] for k,v in scores.items()}))
        for i in range(L):
            val=obj.eval(obj.construct(move(i,-1)),test,qtest)
            group.append(dict(seed=seed,mode=mode,up=i,restore_price=s4[i],slope=s2[i],
                          single_rebuilt_gain=lh-val,ridge_up=-pred['ridge'][2][i],ref_price=lhp,
                          pred_ref=pred['ridge'][3]))
    return items,group

if __name__=='__main__':
    print("error gate",gate(),flush=True)
    lo,hi=(map(int,sys.argv[1:3]) if len(sys.argv)>2 else (81000,81024))
    root=pathlib.Path(sys.argv[3] if len(sys.argv)>3 else 'run')
    root.mkdir(exist_ok=True)
    with mp.Pool(5) as pool, (root/'swaps.csv').open('w') as f,(root/'groups.csv').open('w') as g:
        for i,(items,groups) in enumerate(pool.imap(worker,range(lo,hi))):
            if not i:
                a=csv.DictWriter(f,fieldnames=list(items[0]));a.writeheader()
                b=csv.DictWriter(g,fieldnames=list(groups[0]));b.writeheader()
            a.writerows(items);b.writerows(groups)
            f.flush();g.flush()
            print(lo+i,flush=True)
