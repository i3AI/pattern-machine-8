from pathlib import Path
import sys
import numpy as np
from pm8.trace import predict, METHODS

BASE=Path(__file__).resolve().parent
WORLDS=('tone','path')
SEEDS=range(82600,82620)
N=24*48
RETURN=2*N+8


def world(seed,d):
    rng=np.random.default_rng([seed,WORLDS.index(d)])
    order=rng.permutation(8)
    a=np.arange(8)
    new1=np.column_stack((a,order))
    new2=np.column_stack((a,np.roll(order,-1)))
    train=np.array([(i,j) for i in a for j in a if j not in (order[i],order[(i+1)%8])])
    def rounds(n):
        return [rng.permutation(train) for _ in range(n)]
    combos=np.vstack([*rounds(24),rng.permutation(new1),*rounds(24),rng.permutation(new2),*rounds(4)])
    m=np.ones(len(combos),int)
    m[N+8:RETURN]=-1
    repeats=rng.integers(1,4,len(combos))
    c,q=combos.T
    if d=='tone':
        tags=np.array([-4,-3,-2,-1,1,2,3,4])[:,None]
        f,g=[rng.permutation([-1]*4+[1]*4) for _ in range(2)]
        result=(4*m*f[c]*g[q])[:,None]
    else:
        unit=np.stack([np.cos(a*np.pi/4),np.sin(a*np.pi/4)],1)
        tags=3*unit
        f,g=rng.permutation(a),rng.permutation(a)
        result=4*m[:,None]*unit[(f[c]+g[q])%8]
    axis=np.eye(tags.shape[1])[0]
    zero=axis*0
    levels=[]
    begins=[]
    for i,(b,j) in enumerate(combos):
        begins.append(len(levels))
        levels.extend([zero,tags[b],zero,3*m[i]*axis,zero]+[-6*axis,zero]*repeats[i]+
                      [tags[j],zero,6*axis,zero,result[i]])
    levels=np.stack(levels)
    durations=rng.integers(4,9,len(levels))
    x=np.repeat(levels,durations,axis=0)
    x+=rng.normal(0,.008,x.shape)
    return dict(x=x,levels=levels,durations=durations,begins=np.asarray(begins),
                combos=combos,m=m,repeats=repeats,f=f,g=g)


def path(seed,d):
    return BASE/'runs'/f'{seed}_{d}.npz'


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in WORLDS:
        a=world(seed,d)
        np.savez_compressed(path(seed,d),seed=seed,**a,**predict(a['x'],seed))
        print(seed,d,flush=True)
