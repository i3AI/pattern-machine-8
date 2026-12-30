from pathlib import Path
import sys
import numpy as np
from pm8.mixed_hold import Pair
from pm8.hold import gate,trace,write
BASE=Path(__file__).resolve().parent
DOM=['Pitch','Motion']
WIDTHS=[8,32]
SEEDS=range(86400,86416)
NAMES=['Stack','Chain','Brief','Fixed','Parallel','One','Cut','Old','Linear','Repeat','Zero','Known']
S=8192
D=3*S
def world(seed,k,n):
    r=np.random.default_rng([seed,64])
    mid=np.arange(D)//S==1
    pitch=r.uniform(-np.sqrt(3),np.sqrt(3),(D,2))
    theta=r.uniform(0,2*np.pi)+np.cumsum(r.normal(0,.65,D))
    motion=np.stack((np.cos(theta),np.sin(theta)),1)*np.sqrt(2)
    content=np.where((mid^bool(k))[:,None],motion,pitch)
    def signs(p):
        flag=r.random(D)<p
        i=np.where(flag,3,r.integers(0,3,D))
        return np.column_stack((2*(i//2)-1,2*(i%2)-1)),flag
    a,f=signs(np.where(mid,.25,.35))
    b,s=signs(np.where(mid,.065,.18))
    def hold(x,flag):
        return np.vstack((np.zeros((1,2)),x))[np.maximum.accumulate(flag*(np.arange(D)+1))]
    y=hold(hold(content,f),s)+r.normal(0,.08,(D,2))
    cue=np.column_stack((a,b))
    sep=np.concatenate([np.ones((D,2,1)),cue[:,None]+r.normal(0,.12,(D,2,4))],2)
    noisy=content+r.normal(0,.06,(D,2))
    gen=np.random.default_rng([seed,n,64])
    mix=np.linalg.qr(gen.normal(size=(n,n)))[0]
    x=np.column_stack((content,cue,gen.normal(size=(D,n-6))))@mix+gen.normal(0,.06,(D,n))
    init=gen.normal(0,.2/np.sqrt(n),(2,2,n+3))
    return dict(x=np.column_stack((np.ones(D),x)),y=y,f=f,s=s,cue=sep,content=noisy,init=init)

def linear(x,y):
    q=np.concatenate((x,np.roll(x[:,:,1:],1,axis=0)),2)
    q[0,:,x.shape[2]:]=0
    n=q.shape[-1]
    a=np.zeros((len(x[0]),n,n+2));w=a[:,:,-2:].copy()
    out=np.zeros_like(y)
    for t in range(0,D,64):
        j=slice(t,t+64)
        z=q[j].swapaxes(0,1)
        out[j]=(z@w).swapaxes(0,1)
        a+=z.swapaxes(1,2)@np.concatenate((z,y[j].swapaxes(0,1)),2)
        w=np.linalg.solve(a[:,:,:n]+np.eye(n),a[:,:,n:])
    return out

def known(cue,v,y):
    m=len(v[0])
    w=np.zeros((2,m,5));w[:,:,0]=-1
    h=np.zeros((2,m,2))
    e=np.zeros((2,m,2,5))
    j=np.zeros_like(e[0])
    result=np.zeros_like(y)
    for t in range(D):
        value=v[t]
        for k in range(2):
            z=cue[t,:,k]
            g=gate(w[k],z)
            e[k]=trace(e[k],h[k],value,g,z)
            h[k]=write(h[k],value,g)
            value=h[k]
        result[t]=h[1]
        j=write(j,e[0],g[:,None])
        r=y[t]-h[1]
        w[0]+=.075*np.einsum('nip,ni->np',j,r)
        w[1]+=.075*np.einsum('nip,ni->np',e[1],r)
        np.clip(w,-10,10,out=w)
    return result

def simulate(n,seeds=SEEDS):
    ids=[(s,k) for s in seeds for k in range(2)]
    a=[world(s,k,n) for s,k in ids]
    stack=lambda key:np.stack([u[key] for u in a],axis=1)
    model=Pair(np.stack([u['init'] for u in a]))
    x,y=stack('x'),stack('y')
    pred=np.zeros((D,len(a),len(NAMES),2),'f')
    gates=np.empty((D,len(a),11),'f')
    memory=np.empty_like(y,dtype='f')
    saved={k:[] for k in ['lo','hi']}
    pred[:,:,8]=linear(x,y)
    pred[1:,:,9]=y[:-1]
    pred[:,:,11]=known(stack('cue'),stack('content'),y)
    for t in range(D):
        if t%512==0:
            for key,obj in zip(saved,(model.lower,model.upper)):
                saved[key].append(np.concatenate([obj.w,obj.v.reshape(*obj.w.shape[:2],-1)],2))
        if t==S:model.keep()
        out,cut,old,g,h=model.issue(x[t])
        pred[t,:,:6]=out
        pred[t,:,6]=cut
        pred[t,:,7]=old
        gates[t,:,:5]=g
        gates[t,:,5:]=h
        memory[t]=model.lower.h[:,0]
        model.learn(y[t])
    for i,(s,k) in enumerate(ids):
        yield dict(seed=s,k=k,n=n,y=y[:,i],f=a[i]['f'],s=a[i]['s'],pred=pred[:,i],g=gates[:,i],memory=memory[:,i],
                   **{key:np.stack([v[i] for v in value]) for key,value in saved.items()})
def name(s,k,n):return BASE/'runs'/f'{s}-{DOM[k]}-{n}.npz'
def load(s,k,n):
    with np.load(name(s,k,n)) as z:return dict(z)
if __name__=='__main__':
    n=int(sys.argv[1])
    for a in simulate(n):
        np.savez_compressed(name(a['seed'],a['k'],n),**a)
    print(n,'complete')
