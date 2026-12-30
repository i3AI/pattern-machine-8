"""PYTHONPATH=. python3 experiments/010/run.py SEED"""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from pm8.unit import quant, ridge, bias, taps
from pm8.connections import EPOCH as E, CHECK, Neighborhood, Link
from pm8.coincidence import pool_screen, confirm, exhaustive, sample_pairs

BASE = Path(__file__).resolve().parent
SIZES = (16,64,256)
MODELS = ('pool','sample','all','given','old','alone')
START = 4096+6
ORIGIN = START+4*E
SCREEN, SEARCH = 4096,5120
TEST = SEARCH+E
N = TEST+4096


def world(seed):
    rng = np.random.default_rng(seed)
    n = ORIGIN+N+1
    lag = int(rng.integers(1,5))
    def signs():
        return rng.choice([-1.,1.],size=(n,2))
    stable,first,second = signs(),signs(),signs()
    def observe(x):
        q = np.linalg.qr(rng.normal(size=(2,2)))[0]
        return x @ q + rng.normal(0,.06,x.shape)
    value = (stable[lag:]*stable[:-lag]+first[lag:]*second[:-lag])/np.sqrt(2)
    local = 2.5*np.cumprod(np.where(rng.random((n,2))<.01,-1.,1.),axis=0)
    local[lag+1:] += value[:-1]
    y = observe(local)
    order = rng.permutation(4)
    streams = np.stack([observe(a) for a in (stable,signs(),signs(),signs())])[order]
    hidden = np.stack([quant(observe(a)[ORIGIN-4:-1]) for a in (first,second)],axis=1)
    return dict(y=y,order=order,streams=streams,hidden=hidden,lag=lag)


def preserve(env):
    y,streams = env['y'],env['streams']
    t = np.arange(6,START)
    w = ridge(bias(taps(y,t)), y[t+1])
    scale = np.sqrt(np.mean((y[t+1]-bias(taps(y,t)) @ w)**2,axis=0))
    net = Neighborhood(4)
    path = []
    initial = []
    for j in range(4):
        idx = START+j*E+np.arange(E)
        local = bias(taps(y,idx)) @ w
        err = y[idx+1]-local
        forecast = local+net.predict(streams,idx)
        initial.append(np.stack([forecast,local,y[idx+1]])[:,::64])
        net.update(streams,idx,err,scale)
        path.append([net.active[k].birth if k in net.active else -1 for k in range(4)])
    t = ORIGIN+np.arange(N)
    alone = bias(taps(y,t)) @ w
    old = alone+net.predict(streams,t)
    return dict(old=old,alone=alone,target=y[t+1],path=np.array(path),initial=np.stack(initial),
                scale=scale,baseline=w,stable=int(np.argsort(env['order'])[0]))


def candidates(seed,k,hidden):
    rng = np.random.default_rng([seed,k,10])
    pair = rng.choice(k,2,replace=False)
    x = np.empty((N+4,k,2))
    for j in range(k):
        a = rng.choice([-1.,1.],size=(N+4,2))
        q = np.linalg.qr(rng.normal(size=(2,2)))[0]
        x[:,j] = quant(a @ q + rng.normal(0,.06,a.shape))
    substitute = x[:,pair[1]].copy()
    x[:,pair] = hidden
    return x, pair, substitute


def screen(seed, x, outcome, all_scores=None):
    k = x.shape[1]
    rng = np.random.default_rng([seed,k,20])
    signs = rng.choice([-1.,1.],size=k)
    sparse = sample_pairs(k,rng)
    start = perf_counter()
    p = pool_screen(x[:SCREEN+4],outcome[:SCREEN],signs)
    first = int(p.max(1).argmax())
    confirm_scores = confirm(x[SCREEN:SEARCH+4],outcome[SCREEN:SEARCH],first)
    picked = np.array([first,confirm_scores.max(1).argmax()])
    middle = perf_counter()
    scores = exhaustive(x[:SEARCH+4],outcome[:SEARCH]) if all_scores is None else all_scores
    end = perf_counter()
    sampled = scores[sparse[:,0],sparse[:,1]]
    random_pick = sparse[sampled.max(1).argmax()]
    best = np.unravel_index(scores.argmax(),scores.shape)
    return dict(proposals=np.stack([picked,random_pick,best[:2]]), first=p, second=confirm_scores,
                signs=signs,sparse=sparse,sparse_scores=sampled,all_peak=scores[best],
                all_lag=best[2]+1,seconds=np.array([middle-start,end-middle]))


def test_link(x, pair, previous):
    z = x[:,pair].reshape(N+4,4)
    ix = SEARCH+np.arange(E)
    err = previous['target']-previous['old']
    link = Link(z,ix+4,err[ix],previous['scale'],SEARCH)
    check = ix[CHECK:]
    pred = link.correction(z,check+4)
    denom = np.mean((previous['target'][check]-previous['alone'][check])**2)
    gain = (np.mean(err[check]**2)-np.mean((err[check]-pred)**2))/denom
    accept = gain>.06 and (previous['path'][-1]>=0).sum()<2
    result = previous['old'].copy()
    if accept:
        result[TEST:] += link.correction(z,np.arange(TEST,N)+4)
    return result,gain,accept,link


def evaluate(seed, x, pair, prev):
    error = quant((prev['target']-prev['old'])/prev['scale'])
    result = screen(seed,x,error)
    proposals = np.vstack([result['proposals'],pair])
    result['proposals'] = proposals
    preds = []
    for j,p in enumerate(proposals):
        pred,gain,ok,link = test_link(x,p,prev)
        result[f'link_{j}'] = np.r_[link.encoder.transform[0],link.encoder.transform[1].ravel(),link.head.ravel()]
        preds.append(pred)
        result[f'gain_{j}'] = gain
        result[f'accept_{j}'] = ok
    preds = np.stack([*preds,prev['old'],prev['alone']])
    losses = np.mean((preds-prev['target'])**2,axis=2)
    result['mse'] = np.stack([losses[:,:TEST].mean(1),losses[:,TEST:].mean(1),losses.mean(1)])
    result['predictions'] = preds[:,::32]
    result['inputs'] = np.stack([x[4::32,p] for p in proposals])
    return result


def run(seed,k):
    env = world(seed)
    prev = preserve(env)
    x,pair,substitute = candidates(seed,k,env['hidden'])
    out = dict(seed=seed,k=k,lag=env['lag'],pair=pair,target=prev['target'][::32],
               observation=env['y'][ORIGIN:-1:32], **{key:prev[key] for key in
               ('path','initial','scale','baseline','stable')})
    for case in ('present','absent'):
        if case=='absent':
            x[:,pair[1]] = substitute
        result = evaluate(seed,x,pair,prev)
        out.update({case+'_'+key:v for key,v in result.items()})
    return out


if __name__=='__main__':
    seed=int(sys.argv[1])
    for k in SIZES:
        a=run(seed,k)
        np.savez_compressed(BASE/'runs'/f'{seed}_{k}.npz',**a)
        print(seed,k,np.round(a['present_seconds'],3),flush=True)
