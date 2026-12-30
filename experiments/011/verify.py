"""Exact replay, independent reconstruction, causal and privilege checks."""
import json
import numpy as np
from run import BASE, B, DOMAINS, MODELS, SAMPLE, block, run, world
from score import load, SEEDS, summarize
from pm8.unit import quant, features
from pm8.message import Message


def read(x,m):
    return quant((x-m[:,0]) @ m[:,1:])


def check(seed,d):
    rec = load(seed,d)
    replay = run(seed,d)
    assert rec.keys()==replay.keys()
    for key in rec:
        np.testing.assert_array_equal(rec[key],replay[key])
    x,y,factors,lag = world(seed,d)
    assert np.all((1<=lag)&(lag<=4))
    maps = rec['maps']
    assert maps.shape==(13,8,2,65,3)
    assert (maps[:8,0]==maps[:8,5]).all() and (maps[:8,0]==maps[:8,6]).all()
    assert (maps[5:,5]==maps[5,5]).all() and (maps[:,4]==maps[0,4]).all()
    assert (maps[5:8]==maps[5]).all() and all(np.any(a!=b) for a,b in zip(maps[7:,0],maps[8:,0]))
    for i in range(1,14):
        t = block(i)
        lower = [features(np.hstack([a[t-j] for j in range(5)])) for a in x]
        base = np.column_stack([*[y[t-j] for j in range(6)],np.ones(B)]) @ rec['base']
        err = quant((y[t+1]-base)/rec['rms'])
        sent = np.array([[read(raw,m) for raw,m in zip(lower,pair)] for pair in maps[i-1]])
        np.testing.assert_array_equal(sent[:,:,SAMPLE],rec['sent'][i-1])
        np.testing.assert_array_equal(err[SAMPLE],rec['teacher'][i-1])
        if i<=5 or 8<=i<13:
            for k,offset in [(0,0),(1,512)]:
                for j in range(2):
                    a=err[512:-1]
                    b=sent[k,1-j,512-offset:B-1-offset]
                    returned=quant(np.column_stack([a[:,u]*b[:,v] for u in range(2) for v in range(2)]))
                    model=Message()
                    if i>=8:
                        anchor=maps[5,k,j]
                        model.first=anchor[:,0],anchor[:,1:]
                    model.update(lower[j][512:-1],returned)
                    np.testing.assert_allclose(np.column_stack(model.transform),maps[i,k,j],atol=1e-10)
        if i>=8:
            preds=[]
            for z,u,h in zip(sent,rec['upper'],rec['heads']):
                joint = read(features(np.hstack(z)),u)
                preds.append(base+np.column_stack((joint,np.ones(B))) @ h)
            preds=np.array(preds+[base])
            np.testing.assert_allclose(preds[:,SAMPLE],rec['pred'][i-8],atol=1e-12)
            np.testing.assert_allclose(((preds-y[t+1])**2).mean((1,2)),rec['mse'][i-8],atol=1e-12)


def cut(seed,d):
    rec=load(seed,d)
    x,y,fac,lag=world(seed,d)
    # Replacing all evaluation labels must change the reference only.
    decoy=run(seed,d,(x,y,-np.roll(fac,19,axis=1),lag))
    for k in ('maps','sent','pred'):
        np.testing.assert_array_equal(rec[k][:,:7],decoy[k][:,:7])
    assert not np.array_equal(rec['pred'][:,7],decoy['pred'][:,7])
    for i in [8,11,13]:
        t=block(i)[SAMPLE[12]]
        a,b=x.copy(),y.copy()
        a[:,t+1:] *= -1
        b[t+1:] += 3
        alt=run(seed,d,(a,b,fac,lag),stop=i)
        np.testing.assert_array_equal(alt['maps'],rec['maps'][:i])
        np.testing.assert_array_equal(alt['pred'][-1,:,:13],rec['pred'][i-8,:,:13])
        assert not np.array_equal(alt['pred'][-1,:,13:],rec['pred'][i-8,:,13:])


if __name__=='__main__':
    expected=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    assert expected['models']==list(MODELS)
    for d in DOMAINS:
        assert expected['results'][d]==summarize(d)
        for s in SEEDS:
            check(s,d)
        cut(SEEDS[0],d)
        print(d,'20 replays, maps, predictions, label substitution and causal cuts passed',flush=True)
