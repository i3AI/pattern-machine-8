"""Budgeted sampling of the second B stream, on experiment 012's clock."""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from pm8.connections import history
from pm8.expectation import mixture
from pm8.request import Request,stop
from pm8.unit import bias,code,features,quant

prev=import_module('experiments.012.run')
BASE=Path(__file__).resolve().parent
DOMAINS=prev.DOMAINS
W, N, BATCH, INITIAL = 8,2048,32,256
RULES=('learned','frozen','error','surprise','faint','random','full','echo')
MODELS=RULES+('passive','always')
CYCLES=np.arange(N)


def setup(seed,d):
    w=prev.world(seed,d,probe_rng=np.random.default_rng(seed+200000))
    p,baseline,codes,a,slow,joint=prev.forecast(seed,d,w)
    primary=codes[2]
    t=prev.span(13,17)
    rng=np.random.default_rng(seed+300000)
    direction=rng.normal(size=2)
    direction/=np.linalg.norm(direction)
    side=(w['factor'][0,t] @ direction)>0
    favorable=side^(np.arange(N*W)>=N*W//2)
    available=rng.random(N*W)<np.where(favorable,.95,.05)
    fresh=quant(code(history(w['probe'],t),prev.unpack(p['lower'][1])))
    answer=np.where(available[:,None],fresh,primary)
    raw=bias(joint) @ p['head']
    level=lambda x: (x*x).mean(1)
    state=np.column_stack([a,level(primary),level(slow),level(slow-raw/p['rms'])])
    def evaluate(z):
        up=quant(code(features(np.column_stack((a,z))),prev.unpack(p['upper'])))
        correction=bias(up) @ p['head']
        main=baseline[9,0]+mixture(correction,slow*p['rms']) @ p['direct']
        return np.stack([main,bias(z) @ p['other_head']],1)
    before=baseline[7].transpose(1,0,2)
    np.testing.assert_array_equal(evaluate(primary),before)
    after=evaluate(answer)
    truth=np.stack([w[k][t+1] for k in ('y','other')],1)
    uniform=rng.integers(0,W,N)
    explore=(rng.random(N)<.1)|(CYCLES<INITIAL)
    def windows(x):
        return x.reshape(N,W,*x.shape[1:])
    return dict(seed=seed,domain=d,direction=direction,delay=w['delay'],lag=w['lag'],
                state=windows(state),before=windows(before),after=windows(after),truth=windows(truth),
                primary=windows(prev.digits(primary)),answer=windows(prev.digits(answer)),
                slow=windows(prev.digits(slow)),available=windows(available),side=windows(side),
                weak=windows(prev.masks(w,t)[1]),reverse=windows(w['event'][t]==-1),
                explore=explore,uniform=uniform)


def policy(rule,state,before,truth,explore,uniform,observe):
    # observe receives only the indices to which the policy committed.
    model=Request(rule,INITIAL//BATCH)
    choice=uniform.copy()
    returned=np.zeros(N)
    scores=np.zeros((N,W))
    waits=np.zeros((N//BATCH,W))
    coefs=np.zeros((N//BATCH,21))
    for start in range(0,N,BATCH):
        rows=CYCLES[start:start+BATCH]
        x=state[rows]
        if start>=INITIAL and rule!='random':
            wait=model.policy()
            scores[rows]=model.score(x)
            waits[start//BATCH]=wait
            if model.coef is not None:
                coefs[start//BATCH]=model.coef
            choice[rows]=stop(scores[rows],wait,explore[rows],uniform[rows])
        selected=choice[rows]
        proposed=observe(rows,selected)
        err=lambda pred,target: ((pred-target)**2).mean(-1)
        returned[rows]=(err(before[rows,selected],truth[rows,selected])-
                        err(proposed,truth[rows,selected]))
        if rule=='full':
            feedback=err(before[rows],truth[rows])-err(observe(rows,None),truth[rows])
        elif rule=='error':
            feedback=err(before[rows],truth[rows])
        elif rule in ('learned','frozen','echo'):
            feedback=returned[rows]
        else:
            feedback=None
        model.add(x,selected,feedback)
    return dict(choice=choice,returned=returned,scores=scores,waits=waits,coefs=coefs)


def simulate(record,rule):
    probe=record['before' if rule=='echo' else 'after'][:,:,0]
    def observe(rows,indices):
        if indices is None:
            assert rule=='full'
            return probe[rows]
        return probe[rows,indices]
    return policy(rule,record['state'],record['before'][:,:,0],record['truth'][:,:,0],
                  record['explore'],record['uniform'],observe)


def run(seed,d):
    r=setup(seed,d)
    results=[simulate(r,k) for k in RULES]
    for key in results[0]:
        r[key]=np.stack([v[key] for v in results])
    return r


if __name__=='__main__':
    seed=int(sys.argv[1])
    for d in DOMAINS:
        r=run(seed,d)
        np.savez_compressed(BASE/'runs'/f'{seed}_{d}.npz',**r)
        print(seed,d,np.round(r['returned'][:,INITIAL:].mean(1),3),flush=True)
