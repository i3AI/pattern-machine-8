"""PYTHONPATH=. python3 experiments/009/run.py SEED"""
from pathlib import Path
import sys
import numpy as np
from pm8.connections import EPOCH as E, CHECK, TRAIN, Neighborhood, Link
from pm8.unit import taps, bias, ridge

BASE = Path(__file__).resolve().parent
CASES = ['symbols','motion','interaction']
MODELS = ['group','marginal','locked','given','alone']
START = 4096+6
N = E*36
CHANGES = [12*E+317,24*E+811]
BOUNDARIES = [0,*CHANGES,N]


def world(seed, case):
    rng = np.random.default_rng(seed)
    n = START+N+1
    lag = int(rng.integers(1,5))
    order = rng.permutation(6)
    def bits():
        return np.cumprod(np.where(rng.random((n,2)) < .01,-1.,1.),axis=0)
    def observe(z):
        rotation = np.linalg.qr(rng.normal(size=(2,2)))[0]
        return z @ rotation+rng.normal(0,.06,(n,2))
    if case=='motion':
        effects = rng.normal(size=(4,n,2))
        state = effects.copy()
        for j in range(1,n):
            state[:,j] = .8*state[:,j-1]+.6*effects[:,j]
    else:
        state = rng.choice([-1.,1.],size=(4,n,2))
        effects = state*np.roll(state,lag,axis=1)
    streams = np.stack([observe(z) for z in [state[0],state[0],state[1],state[2],state[3],bits()]])[order]
    middle = (np.arange(n) >= START+CHANGES[0]) & (np.arange(n) < START+CHANGES[1])
    if case=='interaction':
        delayed = np.roll(state[1:3],lag,axis=1)
        signal = state[0]*np.where(middle[:,None],delayed[1],delayed[0])
    else:
        signal = (effects[0]+.75*np.where(middle[:,None],effects[2],effects[1]))/1.25
    signal[:lag] = 0
    y = observe(2.5*bits()+np.vstack([np.zeros(2),signal[:-1]]))
    return dict(streams=streams, y=y, order=order, lag=lag)


def baseline(y):
    ix = np.arange(6,START)
    w = ridge(bias(taps(y,ix)), y[ix+1])
    error = y[ix+1]-bias(taps(y,ix)) @ w
    scale = np.sqrt(np.mean(error**2, axis=0))
    local = bias(taps(y,START+np.arange(N))) @ w
    return local, scale, w


def discover(streams, residual, scale, method):
    net = Neighborhood(len(streams),marginal=method=='marginal')
    path = np.full((36,6),-1,int)
    probes = np.full(36,-1,int)
    correction = np.zeros_like(residual)
    for j in range(36):
        ix = j*E+np.arange(E)
        for k,link in net.active.items():
            path[j,k] = link.birth-START
        correction[ix] = net.predict(streams,START+ix)
        if method!='locked' or j<6:
            probes[j] = net.update(streams,START+ix,residual[ix],scale)
    return correction,path,probes


def privileged(env, residual, scale, joint=False):
    inv = np.argsort(env['order'])
    streams = env['streams'][inv]
    output = np.zeros_like(residual)
    def apply(source, begin, end):
        train = begin+np.arange(E)
        link = Link(source,START+train,residual[train],scale,START+begin)
        test = np.arange(begin+E,end)
        output[test] += link.correction(source,START+test)
    if not joint:
        apply(streams[0],0,N)
    for k,start,stop in zip([2,3,2],BOUNDARIES,BOUNDARIES[1:]):
        source = np.column_stack([streams[0],streams[k]]) if joint else streams[k]
        apply(source,start,stop)
    return output


def run(seed,case,env=None):
    if env is None:
        env = world(seed,case)
    y = env['y']
    local,scale,w = baseline(y)
    target = y[START+1:]
    residual = target-local
    corr,paths,probes = [list(v) for v in zip(*(discover(env['streams'],residual,scale,m)
                                               for m in MODELS[:3]))]
    corr.extend([privileged(env,residual,scale),np.zeros_like(local)])
    if case=='interaction':
        corr.append(privileged(env,residual,scale,joint=True))
    predictions = np.stack(corr)+local
    losses = np.mean((predictions-target)**2,axis=-1)
    # Segment sums preserve the change boundaries even inside epochs.
    edges = np.unique(np.r_[np.arange(37)*E, CHANGES, np.array(CHANGES)+2*E])
    samples = np.arange(0,N,64)
    return dict(seed=seed, lag=env['lag'], order=env['order'], baseline=w, scale=scale,
                edges=edges, sums=np.add.reduceat(losses,edges[:-1],axis=1),
                paths=np.stack(paths), probes=np.stack(probes), predictions=predictions[:,samples],
                target=target[samples], observation=y[START+samples], index=samples,
                inputs=env['streams'][:,START+samples])


if __name__=='__main__':
    seed = int(sys.argv[1])
    for case in CASES:
        r = run(seed,case)
        np.savez_compressed(BASE/'runs'/f'{seed}_{case}.npz',**r)
        print(seed,case,flush=True)
