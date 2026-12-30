from pathlib import Path
import sys
import numpy as np
from pm8.multirate import B,clock,packets,population,hold,correct
from pm8.referral import skip

BASE=Path(__file__).resolve().parent
SEEDS=range(85200,85220)
CASES=['Motion','Bursts']
SIZES=[12,36]
T=9216
METHODS=['Fast','Alone','Repeat','Self','Forward','Late','Fixed','Regular','Direct','Long']
LAGS=np.array([0,5,11,17])


def world(s,c,n):
    r=np.random.default_rng([s,52,CASES.index(c)])
    length=T+33
    time=np.arange(length)-32
    groups=9
    speed=1+((time>=3072)&(time<6144))
    if c=='Motion':
        starts=r.random((groups,length))<1/80
        starts[:,0]=True
        idx=np.maximum.accumulate(starts*np.arange(length),axis=1)
        period=np.take_along_axis(r.uniform(36,84,idx.shape),idx,axis=1)
        phase=r.uniform(0,2*np.pi,(groups,1))+np.cumsum(2*np.pi*speed/period+r.normal(0,.04,idx.shape),axis=1)
        src=np.sin(phase)+.3*np.sin(2*phase+.4)
    else:
        src=np.empty((groups,length))
        for a in src:
            pos=0
            v=r.choice([-1.,1.])
            while pos<length:
                d=r.integers(9,33) if speed[pos]==2 else r.integers(18,65)
                a[pos:pos+d]=v
                pos+=d
                v=-v
    location=np.arange(36)
    y=src[location[:,None]//4,32+np.arange(T+1)-LAGS[location%4,None]]
    y=y*r.choice([-1.,1.],(36,1))
    if c=='Motion':
        ar=r.normal(0,.2,y.shape)
        for j in range(1,T+1):ar[:,j]+=.65*ar[:,j-1]
        raw=y+ar+r.normal(0,.65,y.shape)
    else:raw=y*np.where(r.random(y.shape)<.22,-1.,1.)
    order=np.random.default_rng([s,52,CASES.index(c),n]).permutation(n)
    return raw[order],y[order],order


def draws(seeds,c,n,level):
    first=[]
    ranks=[]
    for s in seeds:
        r=np.random.default_rng([s,52,CASES.index(c),n,level])
        a=skip(r.integers(n-1,size=n),np.arange(n)[:,None])
        b=skip(r.integers(n-2,size=n),np.column_stack([np.arange(n),a]))
        first.append(np.column_stack([a,b]))
        ranks.append(r.integers(n-3,size=(n,T//(B*2))))
    return np.vstack(first),np.vstack(ranks)


def run(seeds,c,n):
    x,y,order=map(np.concatenate,zip(*(world(s,c,n) for s in seeds)))
    fast,own,links,_=population(x,n,draws(seeds,c,n,0))
    upper_draw=draws(seeds,c,n,1)
    e=clock(x,fast)
    means,ts=packets(x,e)
    f,p,up,full=population(means,n,upper_draw,ts,e)
    fixed,_,other,_=population(means,n,upper_draw,ts,e,True)
    reg=clock(x,fast,True)
    samples,times=packets(x,reg)
    regular,_,rout,_=population(samples,n,upper_draw,times,reg)
    scalars=[hold(f,e),hold(p,e),hold(full[:,:,7],e),hold(f,np.maximum(0,e-8)),hold(fixed,e),hold(regular,reg)]
    long=np.lib.stride_tricks.sliding_window_view(np.pad(x[:,:T],((0,0),(31,0))),32,axis=1)
    pred=np.empty((len(x),T,len(METHODS)))
    pred[:,:,0]=fast
    pred[:,:,1]=own
    pred[:,:,2:]=fast[:,:,None]+correct(x,fast,[v[...,None] for v in scalars]+[hold(full,e),long])
    def loss(a):
        err=(a[:,1:,None]-pred).reshape(len(x),T//B,B,-1)
        return np.square(err).sum(2)
    observed=loss(x)
    clean=loss(y)
    for j,s in enumerate(seeds):
        sl=slice(j*n,(j+1)*n)
        events=e[sl,:-1]
        length=(events[:,-1].max()+B-1)//B
        u=events[:,-1].max()
        yield dict(seed=s,raw=x[sl],signal=y[sl],order=order[sl],fastlinks=links[sl],events=events.astype('u2'),
                   upper=up[sl,:length],fixed=other[sl,:length],regular=rout[sl],obs=observed[sl],clean=clean[sl],
                   sample=pred[sl,::B],first=pred[sl][0],unit=f[sl,:u],means=means[sl,:u],
                   regpred=regular[sl,:T//8-1],fixedpred=fixed[sl,:u])


def name(s,c,n):return BASE/'runs'/f'{s}-{c}-{n}.npz'


def load(s,c,n):
    with np.load(name(s,c,n)) as z:return dict(z)


if __name__=='__main__':
    for c in CASES:
        for n in SIZES:
            for j in range(0,20,2):
                for a in run(SEEDS[j:j+2],c,n):
                    np.savez_compressed(name(a['seed'],c,n),**a)
                print(c,n,j,flush=True)
