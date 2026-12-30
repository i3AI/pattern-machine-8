"""Synthetic melodies and reaches with matched endings and unannounced transformations."""
from pathlib import Path
import sys
import numpy as np
from pm8.recall import BLOCK,Recall,detect,NAMES

BASE=Path(__file__).resolve().parent
SEEDS=range(81900,81920)
DOMAINS=('pitch','motion')
SPEEDS=('fast','slow')
SETS=('held','seen','novel')
TRAIN=680


def vectors(angle):
    return np.column_stack((np.cos(angle),np.sin(angle)))


def patterns(rng,d):
    circle=vectors(np.arange(8)*np.pi/4)
    if d=='pitch':
        pool=np.array([-5,-4,-3,-1,1,2,3,4,5])[:,None]
        axes=np.ones((4,1))
        offsets=np.arange(-14.,15.,4)[:,None]
    else:
        pool=5*circle
        axes=circle[:4]
        offsets=12*circle
    bridge=np.zeros((2,pool.shape[1]))
    bridge[0,0]=-2
    motifs=[]
    while len(motifs)<8:
        prefix=pool[rng.choice(len(pool),4,replace=False)]
        if any(np.array_equal(a[:4],prefix) for a in motifs):
            continue
        j=len(motifs)
        answer=4*axes[j//2]*(-1)**j
        motifs.append(np.vstack((prefix,bridge,answer,-.5*answer)))
    return np.stack(motifs),np.vstack((offsets,17*axes,-17*axes))


def design(seed,d):
    rng=np.random.default_rng(seed)
    motifs,offsets=patterns(rng,d)
    train=[]
    for m in rng.integers(8,size=TRAIN):
        shift=rng.choice([j for j in range(8) if j%4!=m//2])
        train.append((m,shift,-1,-1))
    test=[]
    for m in range(8):
        p=m//2
        for group,choices in enumerate(((p,p+4),((p+1)%8,(p+5)%8),(8+p,12+p))):
            for off in choices:
                for rep in range(3):
                    test.append((m,off,group,rep))
    rng.shuffle(test)
    return motifs,offsets,np.array(train+test)


def render(seed,d,speed,plan):
    motifs,offsets,rows=plan
    rng=np.random.default_rng(seed+30000)
    dim=motifs.shape[-1]
    levels=(motifs[rows[:,0]]+offsets[rows[:,1],None]).reshape(-1,dim)
    lengths=rng.integers(7,10,(len(rows),8))
    lo,hi=(4,6) if speed=='fast' else (12,15)
    lengths[TRAIN:]=rng.integers(lo,hi,(len(rows)-TRAIN,8))
    paired={}
    for i,(m,off,group,rep) in enumerate(rows[TRAIN:],TRAIN):
        lengths[i,4:6]=paired.setdefault((m//2,off,rep),lengths[i,4:6].copy())
    lengths=lengths.ravel()
    starts=np.cumsum(np.r_[0,lengths[:-1]])
    signal=np.repeat(levels,lengths,axis=0)
    if d=='motion':
        signal[starts[1:]]=.5*(levels[:-1]+levels[1:])
    noise=rng.normal(0,.035,signal.shape)
    paired={}
    for i,(m,off,group,rep) in enumerate(rows[TRAIN:],TRAIN):
        sl=slice(starts[8*i+4],starts[8*i+6])
        noise[sl]=paired.setdefault((m//2,off,rep),noise[sl].copy())
    return signal+noise,starts,levels


def simulate(seed,d):
    plan=design(seed,d)
    for speed in SPEEDS:
        x,starts,levels=render(seed,d,speed,plan)
        times,threshold=detect(x)
        cut=starts[TRAIN*8]
        out=Recall().process(x,times,cut)
        yield speed,dict(**out,seed=seed,x=x,times=times,threshold=threshold,cut=cut,
                         starts=starts,levels=levels,motifs=plan[0],offsets=plan[1],rows=plan[2])


def path(s,d,v):
    return BASE/'runs'/f'{s}_{d}_{v}.npz'


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        for v,result in simulate(seed,d):
            np.savez_compressed(path(seed,d,v),**result)
