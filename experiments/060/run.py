from pathlib import Path
import sys
import numpy as np
import importlib.util
from pm8.acting import Pair
from pm8.requests import decide

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('streams',BASE.parent/'059/run.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
D,G,B,CASES,WIDTHS=old.D,old.G,old.B,old.CASES,old.WIDTHS
SEEDS=range(86000,86016)
ROLES=['Sender','Receiver']
NAMES=['Signed','Separate','Probe','Surprise','Fixed','Idle','Random','Silent','Shadow']
TIMES=[31,1023,2047,2048,2080,2304,3072,4095]
K=len(NAMES)
# Which model supplies weights, which trajectory supplies the prior level.
MODEL=[0,1,2,3,4,0,0,0,5]
PATH=[0,1,2,3,4,5,6,7,2]
METRICS=['cost','forecast','both','effect']
def inputs(seed,d,c):
    order,signs,init,flip,axes,mix,dis,noise,mask,cmd,_,eps,eta=old.inputs(seed,d)
    w=CASES.index(c)
    ix=[w,1-w]
    rng=np.random.default_rng([seed,60,d])
    fresh=rng.normal(size=mix.shape)/np.sqrt(d)
    pref=rng.choice([-1,1],size=(2,1,2*d))
    goal=pref*np.where(rng.random(cmd.shape)<.9,1,-1)
    goal[:,G:]*=-1
    explore=rng.random(cmd.shape)<.25
    explore[1-w,G:]=False
    event=np.empty_like(flip)
    event[0]=init
    for t in range(1,D):event[t]=event[t-1,order]*signs*flip[t]
    e=np.column_stack([event,dis[w]])
    x=np.vstack([e[:G]@mix[w],e[G:]@fresh[w]])+noise[w]
    gain=1.5*event@axes[ix].transpose(0,2,1)
    return x,mask[w],goal[ix]*.7,cmd[ix],explore[ix],gain,eps[ix],eta[ix],ix


def physical(ix,v,u,eps,eta):
    sums=np.zeros_like(v)
    for i in range(8):
        for j,w in enumerate(ix):
            v[j]=old.advance(w,v[j],0 if i<3 else u[j],eps[j,i])
        sums+=v
    return sums/8+eta


def run(seed,d,c):
    x,mask,goal,random,explore,gain,eps,eta,ix=inputs(seed,d,c)
    n=2*d
    models=[Pair(n,6*d,r) for r in NAMES[:5]+['Shadow']]
    state=np.zeros((2,K,n))
    dims=(2,D,K,n)
    a=np.empty(dims,'i1')
    g=np.empty_like(a)
    prev,y,b,s,plus,minus,initial=[np.empty(dims) for _ in range(7)]
    expected=np.empty((D,6,6*d))
    last=np.zeros_like(state)
    for t in range(0,D,B):
        h=slice(t,t+B)
        for j,m in enumerate(models):
            col=j if j<5 else 8
            s[:,h,col],expected[h,j]=m.issue(x[h],mask[h])
        s[:,h,5:8]=s[:,h,0:1]
        s[1,h,7]=models[0].reader.w[0]
        weights=np.array([[m.history[j].w for m in models] for j in range(2)])[:,MODEL]
        for k in range(t,t+B):
            initial[:,k]=state
            if k>G:last[1]=0
            prev[:,k]=last
            b[:,k]=np.einsum('jki,jkin->jkn',last,weights[:,:,1:])+weights[:,:,0]
            g[:,k]=decide(s[:,k]*(goal[:,k,None]-b[:,k]),s[:,k]**2)
            a[:,k]=g[:,k]
            if k<B:a[:,k]=random[:,k,None]
            a[:,k,2:4]=np.where(explore[:,k,None],random[:,k,None],a[:,k,2:4])
            a[:,k,5]=0
            a[:,k,6]=random[:,k]
            a[:,k,7][0]=a[0,k,0]
            a[:,k,8]=a[:,k,2]
            y[:,k]=physical(ix,state,gain[:,k,None]*a[:,k],eps[:,k],eta[:,k,None])
            last=y[:,k].copy()
        for j,m in enumerate(models):
            q=j if j<5 else 2
            m.teach(prev[:,h,q],a[:,h,q],g[:,h,q],y[:,h,q],b[:,h,j if j<5 else 8],t==0,t>=G)
    for out,sign in [(plus,1),(minus,-1)]:
        for j,w in enumerate(ix):
            v=initial[j].copy()
            z=0
            for i in range(8):
                v=old.advance(w,v,0 if i<3 else gain[j,:,None]*sign,eps[j,:,i,None])
                z=z+v
            out[j]=z/8+eta[j,:,None]
    loss=lambda q:(q**2).mean(-1)
    return dict(seed=seed,goal=goal,act=a,greedy=g,y=y,cost=loss(y-goal[:,:,None]),
                forecast=loss(b+a*s-y),both=(loss(b+s-plus)+loss(b-s-minus))/2,
                effect=loss(s-(plus-minus)/2),x=x[TIMES],mask=mask[TIMES],expected=expected[TIMES],
                base=b[:,TIMES],slope=s[:,TIMES],plus=plus[:,TIMES],minus=minus[:,TIMES],
                previous=prev[:,TIMES],start=initial[:,TIMES])

def name(seed,d,c):return BASE/'runs'/f'{seed}-{d}-{c}.npz'
def load(seed,d,c):
    with np.load(name(seed,d,c)) as a:return dict(a)

if __name__=='__main__':
    i=int(sys.argv[1])
    d,c=WIDTHS[i//2],CASES[i%2]
    for seed in SEEDS:
        np.savez_compressed(name(seed,d,c),**run(seed,d,c))
        if seed==SEEDS.start:print(d,c,'first saved',flush=True)
    print(d,c,'complete')
