"""A continuous scalar grammar or a family of translated two-dimensional paths."""
from pathlib import Path
import sys
import numpy as np
from pm8.stream import predict,METHODS

BASE=Path(__file__).resolve().parent
SEEDS=range(82500,82520)
WORLDS=('tone','path')
LENGTH=96
BLOCKS=9
TOTAL=BLOCKS*LENGTH
PROBE=np.arange(2,BLOCKS)*LENGTH


def generate(seed,world):
    rng=np.random.default_rng([seed,WORLDS.index(world)])
    m=np.repeat(np.where(np.arange(BLOCKS)%2==0,1,-1),LENGTH)
    durations=rng.integers(4,9,(TOTAL,6))
    durations[LENGTH::LENGTH]=rng.integers(9,12,(BLOCKS-1,6))
    durations[:,4]=durations[:,3]
    odd=np.zeros(TOTAL,bool)
    for i in range(BLOCKS):
        odd[i*LENGTH+rng.choice(np.arange(16,80),4,replace=False)]=True
    if world=='tone':
        lookup=rng.permutation([-4.,-4.,4.,4.])
        ids=np.concatenate([rng.permutation(4) for _ in range(TOTAL//4)])
        baseline=rng.integers(-3,4,(TOTAL,1))*2.
        def levels(sign):
            out=np.zeros((TOTAL,6,1))
            out[:,:,0]=np.column_stack((5*sign,2*ids-3,np.full(TOTAL,2),np.full(TOTAL,-2),
                                        np.zeros(TOTAL),sign*lookup[ids]))
            return out
    else:
        phi=rng.uniform(0,2*np.pi,TOTAL)
        u=np.stack([np.cos(phi),np.sin(phi)],1)
        v=u[:,::-1]*[-1,1]
        baseline=rng.uniform(-6,6,(TOTAL,2))
        def levels(sign):
            out=np.zeros((TOTAL,6,2))
            out[:,0]=-3*u
            out[:,1]=-3*u+2*sign[:,None]*v
            out[:,3,0]=1
            out[:,5]=-3*sign[:,None]*u
            return out
    real,other=levels(m),levels(-m)
    real[odd,5]*=-1
    starts=(durations.ravel().cumsum()-durations.ravel()).reshape(-1,6)
    clean=real+baseline[:,None]
    alt=other+baseline[:,None]
    x=np.repeat(clean.reshape(-1,clean.shape[-1]),durations.ravel(),axis=0)
    x+=rng.normal(0,.015,x.shape)
    return dict(x=x,starts=starts,clean=clean,alternate=alt,durations=durations,odd=odd)


def counterfactual(w,i):
    start=w['starts'][i]
    x=w['x'][:start[-1]+1].copy()
    for j in range(6):
        if np.array_equal(w['alternate'][i,j],w['clean'][i,j]):
            continue
        t=slice(start[j],start[j]+w['durations'][i,j])
        x[t]+=w['alternate'][i,j]-w['clean'][i,j]
    return x


def simulate(w):
    r=predict(w['x'],w['starts'].ravel())
    r['cf']=np.stack([predict(counterfactual(w,i))['pred'][-1,0] for i in PROBE])
    return r


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


if __name__=='__main__':
    seed=int(sys.argv[1])
    for world in WORLDS:
        w=generate(seed,world)
        out=simulate(w)
        np.savez_compressed(path(seed,world),seed=seed,**w,**out)
