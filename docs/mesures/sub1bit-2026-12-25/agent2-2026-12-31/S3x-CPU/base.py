"""Simulations synthétiques pour la PR73. Colonnes internes en anglais. Aucun modèle réel."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from scipy.special import expit
from time import perf_counter as clock
import csv, sys, pathlib, multiprocessing as mp, json
from itertools import product
D,H,L,V,K,N,T=32,64,8,24,3,256,1024
A=0.36
def norm(x):
    return x/np.sqrt(1.e-5+np.mean(x*x,axis=-1,keepdims=True))
def dn(x):
    q=norm(x)
    return (np.eye(D)-q[:,:,None]*q[:,None,:]/D)/np.sqrt(1e-5+(x*x).mean(1))[:,None,None]
def act(x,U):
    v=norm(x)@U
    return v*expit(v)
def fw(x,M,start=0,save=False):
    U,W,B=M; state=[]; h=x
    for j in range(start,L):
        y=act(h,U[j]); state.append((h,y)); h=h+y@W[j]
    state.append((h,None))
    z=norm(h)@B
    return (z,state) if save else z
def jac(st,M):
    U,W,B=M
    read=dn(st[-1][0])@B
    J=read.copy()
    for j in range(L-1,K,-1):
        h=st[j][0]; u=norm(h)@U[j]; s=expit(u)
        J=J+dn(h)@U[j]@((s+u*s*(1-s))[:,:,None]*(W[j]@J))
    return J,read
def lp(z):
    a=z-z.max(-1,keepdims=True)
    return a-np.log(np.exp(a).sum(-1,keepdims=True))
def kl(logp,z):
    return (np.exp(logp)*(logp-lp(z))).sum(-1).mean(-1)
def agr(logp,z):
    return (logp.argmax(-1)==z.argmax(-1)).mean(-1)
def make(r):
    M=[r.normal(size=(L,D,H))/np.sqrt(D), A*r.normal(size=(L,H,D))/np.sqrt(H),
       r.normal(size=(D,V))/np.sqrt(D)]
    init=[a.copy() for a in M]
    # nonlinear teacher logits for distillation
    U0=r.normal(size=(D,H))/np.sqrt(D); B0=r.normal(size=(H,V))/np.sqrt(H)
    C0=r.normal(size=(D,V))/np.sqrt(D)
    def teacher(x):
        return lp(2*(act(x,U0)@B0+.6*norm(x)@C0))
    def fresh(bs): return r.normal(size=(bs,D))
    x0=fresh(768); a0=teacher(x0)
    stats=dict(teacher0=kl(a0,fw(x0,M)),agree0=agr(a0,fw(x0,M)))
    m=[np.zeros_like(a) for a in M]; v=[np.zeros_like(a) for a in M]
    for step in range(1,501):
        x=fresh(96); p=np.exp(teacher(x)); z,st=fw(x,M,save=True)
        u,w,b=M
        out=(np.exp(lp(z))-p)/len(x)
        gb=norm(st[-1][0]).T@out
        def back(h,g):
            hn=norm(h)
            return (g-hn*np.mean(g*hn,axis=-1,keepdims=True))/np.sqrt(np.mean(h*h,-1,keepdims=True)+1e-5)
        g=back(st[-1][0],out@b.T)
        gu=np.zeros_like(u);gw=np.zeros_like(w)
        for j in reversed(range(L)):
            h,y=st[j];hn=norm(h);a=hn@u[j];s=expit(a)
            gw[j]=y.T@g; z1=(g@w[j].T)*(s+a*s*(1-s))
            gu[j]=hn.T@z1;g=g+back(h,z1@u[j].T)
        for j,grad in enumerate([gu,gw,gb]):
            m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
            M[j]-=(.004 if step<=400 else .001)*np.sqrt(1-.999**step)/(1-.9**step)*m[j]/(np.sqrt(v[j])+1e-8)
    stats.update(teacher1=kl(a0,fw(x0,M)),agree1=agr(a0,fw(x0,M)))
    return init,M,stats
