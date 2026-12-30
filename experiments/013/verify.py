"""Replay the policy with a sealed sensor and reconstruct credit and decisions."""
import json
import numpy as np
from pm8.unit import bias,features,ridge
from run import (BASE,DOMAINS,RULES,MODELS,prev,run,policy,simulate,
                 CYCLES,N,W,INITIAL,BATCH)
from score import SEEDS,load,metrics,summarize,WINDOWS


def check(seed,d):
    rec=load(seed,d)
    replay=run(seed,d)
    assert rec.keys()==replay.keys()
    for key in rec:
        np.testing.assert_array_equal(rec[key],replay[key])
    # The physical worlds and unqueried forecasts must match 012 exactly.
    orig=prev.world(seed,d)
    p,base,codes,_,_,_=prev.forecast(seed,d,orig)
    np.testing.assert_array_equal(rec['before'].reshape(-1,2,2),base[7].transpose(1,0,2))
    np.testing.assert_array_equal(rec['primary'].reshape(-1,2),prev.digits(codes[2]))
    np.testing.assert_array_equal(rec['after'][~rec['available']],rec['before'][~rec['available']])
    decisions=rec['choice']
    assert ((decisions>=0)&(decisions<W)).all()
    assert (decisions[:,rec['explore']]==rec['uniform'][rec['explore']]).all()
    def loss(k):
        return ((rec[k]-rec['truth'])**2).mean(-1)
    a,b=loss('before'),loss('after')
    for k,rule in enumerate(RULES):
        take=decisions[k]
        reward=(a-b)[CYCLES,take,0] if rule!='echo' else np.zeros(N)
        np.testing.assert_array_equal(reward,rec['returned'][k])
        if rule not in ('random',):
            for i in range(INITIAL,N,BATCH):
                # Recreate the first acceptable tick without looking ahead.
                bound=rec['waits'][k,i//BATCH]
                assert bound[-1]==-np.inf
                v=rec['scores'][k,i:i+BATCH]
                for j in np.flatnonzero(~rec['explore'][i:i+BATCH]):
                    actual=next(h for h in range(W) if v[j,h]>=bound[h])
                    assert take[i+j]==actual
                if rule=='learned':
                    hist=np.arange(i-INITIAL,i)
                    x=rec['state'][hist]
                    weights=ridge(bias(features(x[np.arange(INITIAL),take[hist]])),reward[hist])
                    np.testing.assert_allclose(weights,rec['coefs'][k,i//BATCH],atol=1e-11)
                    prior=bias(features(x.reshape(-1,5))) @ weights
                    expected=prior.mean()
                    for h in range(6,-1,-1):
                        np.testing.assert_allclose(bound[h],expected,atol=1e-11)
                        expected=np.maximum(prior,expected).mean()
    # Leave only chosen forecasts visible. Alter every unobserved return and
    # every unchosen target, including the entire second task.
    restricted=decisions[0]
    limited=np.full((N,W,2),np.nan)
    limited[CYCLES,restricted]=rec['truth'][CYCLES,restricted,0]
    def observe(rows,indices):
        assert indices is not None
        np.testing.assert_array_equal(indices,restricted[rows])
        return rec['after'][rows,indices,0]
    sealed=policy('learned',rec['state'],rec['before'][:,:,0],limited,
                  rec['explore'],rec['uniform'],observe)
    for key in sealed:
        np.testing.assert_array_equal(sealed[key],rec[key][0])
    # Check primary savings directly from the selected two-coordinate forecasts.
    stats=metrics(rec)
    saved=stats['saved'][0]
    for k in range(len(MODELS)):
        out=rec['before'].copy()
        if k<len(RULES)-1:
            j=decisions[k]
            out[CYCLES,j]=rec['after'][CYCLES,j]
        if k==len(MODELS)-1:
            out=rec['after']
        mse=((out-rec['truth'])**2).mean(-1)[INITIAL:].sum((0,1))
        np.testing.assert_allclose(1-mse/a[INITIAL:].sum((0,1)),saved[k],atol=1e-11)
        split=lambda x:x.reshape(16,-1,2).sum(1)
        trend=1-split(((out-rec['truth'])**2).mean(-1))/split(a)
        np.testing.assert_allclose(trend,stats['series'][:,k],atol=1e-11)


def cut(d):
    r=load(SEEDS[0],d)
    for i in [INITIAL,1023,1024,1459,N-1]:
        j=r['choice'][0,i]
        changed={k:v.copy() for k,v in r.items()}
        changed['state'][i,j+1:]*=-4
        changed['state'][i+1:]*=-4
        for k in ('after','truth'):
            changed[k][i:]+=2.25 if k=='truth' else -1.75
        actual=simulate(changed,'learned')
        np.testing.assert_array_equal(actual['choice'][:i+1],r['choice'][0,:i+1])


if __name__=='__main__':
    summary=json.loads((BASE/'summary.json').read_text())
    assert summary['models']==list(MODELS) and summary['windows']==list(WINDOWS)
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for d in DOMAINS:
        assert summary['results'][d]==summarize(d)
        for s in SEEDS:
            check(s,d)
        cut(d)
        print(d,'20 replays, inheritance, ordered stopping, chosen-only credit, echo and causal cuts passed',flush=True)
