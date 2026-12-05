"""Reduced cortical assembly model (not full HH). Local updates, no backprop.
80 principal cells + 20 inhibitory proxies per module, 24 sensory afferents.
"""
import numpy as np
from numba import njit

class Network:
    def __init__(self, modules, vocab, seed):
        r=np.random.default_rng(seed); n=80*modules
        self.n=n
        self.code=np.zeros((vocab,24))
        for x in self.code: x[r.choice(24,6,replace=False)]=1
        self.pre=np.empty((n,16),np.int64)
        for i in range(n):
            m=i//80; self.pre[i,:12]=m*80+r.choice(80,12,replace=False)
            self.pre[i,12:]=max(0,(m-1)//2)*80+r.choice(80,4,replace=False)
        self.w=r.uniform(.05,.6,(n,24)); self.u=r.uniform(.05,.6,(n,16))
        self.usage=np.full(n,.075)
        self.decay=np.array([(.48,.7,.86,.94)[(i//20+i//80)%4] for i in range(n)])

@njit(cache=True)
def encode(x, code, pre, w, u, usage, decay, learn, recur, reset):
    n=len(w); m=n//80; tr=np.zeros(n); v=np.zeros(n); inhib=np.zeros((m,20)); f=np.zeros((len(x),n*2),np.float32)
    sp=np.zeros(n); score=np.zeros(n)
    for t,token in enumerate(x):
        if reset: tr[:]=0;v[:]=0;inhib[:]=0
        sp[:]=0
        for i in range(n):
            a=0.;b=0.;wa=1e-9;ub=1e-9
            for j in range(24):a+=w[i,j]*code[token,j];wa+=w[i,j]
            if recur:
                for j in range(16):b+=u[i,j]*tr[pre[i,j]];ub+=u[i,j]
            a/=wa;b/=ub
            v[i]=.12*v[i]+a+.85*b+1.8*a*b
            score[i]=v[i]-.45*(usage[i]-.075)-.025*inhib[i//80,(i%80)//4]
        for k in range(m):
            for q in range(6):
                best=-1;high=-1e20
                for i in range(k*80,(k+1)*80):
                    if sp[i]==0 and score[i]>high:high=score[i];best=i
                sp[best]=1
            for j in range(20):
                i=k*80+j*4;inhib[k,j]=.6*inhib[k,j]+.4*(sp[i]+sp[i+1]+sp[i+2]+sp[i+3])/4
        if learn:
            for i in range(n):
                usage[i]=.995*usage[i]+.005*sp[i]
                if sp[i]:
                    for j in range(24):w[i,j]=min(1.,max(.03,w[i,j]+.04*(code[token,j]-w[i,j])))
                    if recur:
                        for j in range(16):u[i,j]=min(1.,max(.03,u[i,j]+.035*(tr[pre[i,j]]-u[i,j])))
        norm=0.
        for i in range(n):
            tr[i]=max(sp[i],tr[i]*decay[i]);v[i]*=(1-.7*sp[i]);
            f[t,i]=sp[i];f[t,n+i]=.8*tr[i] if tr[i]>.07 else 0.
            norm+=f[t,i]**2+f[t,n+i]**2
        f[t]/=max(1.,np.sqrt(norm))
    return f

@njit(cache=True)
def readout(f,y,w,bias,order,train,eta):
    good=0;loss=0.;total=0
    for row in order:
        target=y[row]
        if target<0:continue
        active=np.flatnonzero(f[row]);a=bias.copy()
        for j in range(len(a)):
            for i in active:a[j]+=w[j,i]*f[row,i]
        p=np.exp(a-a.max());p/=p.sum();good+=np.argmax(p)==target;loss-=np.log(max(1e-15,p[target]));total+=1
        if train:
            for j in range(len(a)):
                e=eta*((1. if j==target else 0.)-p[j]);bias[j]+=.1*e
                for i in active:w[j,i]+=e*f[row,i]
    return good/total,np.exp(loss/total),total

def features(net,rows,recur=True,reset=False):
    xx=[];yy=[]
    for x,y in rows:
        z=encode(x,net.code,net.pre,net.w,net.u,net.usage,net.decay,False,recur,reset);keep=y>=0
        xx.append(z[keep]);yy.append(y[keep])
    return np.concatenate(xx),np.concatenate(yy)
