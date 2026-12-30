"""Distinguish finding the true window from finding some useful physical ticks."""
import json
import numpy as np
from pm8.unit import bias,quant,features
from pm8.cascade import window
from pm8.relevance import apply
from score import BASE,DOMAINS,SEEDS,age,load
from run import stream


def weights(state,cue):
    code=quant((features(cue)-state[:27])@state[27:81].reshape(27,2))
    return bias(code)@state[81:].reshape(3,6)


def examine(seed,d):
    a=load(seed,d)
    test=stream(seed,DOMAINS[1-DOMAINS.index(d)],True)
    lo,hi=a['states'][0,-1]
    upper=weights(hi,test['hi'][5:])
    phase=test['phase']
    chosen=a['test_phase'][:,0].astype(int)
    settled=age(phase)>=12
    valid=settled[5:]
    y=test['y'][5:][valid]
    pair=np.flatnonzero(test['a'].any(0))
    def replay(p,edit):
        end=test['last']-p
        w=weights(lo,test['lo'][end-edit])
        v=test['x'][end[:,None]-np.arange(6)]
        pred=apply(upper,window(quant(apply(w,v))))
        if p is chosen and not edit:
            np.testing.assert_allclose(pred,a['test_pred'][5:,0],atol=1e-6)
        saved=1-((pred[valid]-y)**2).sum()/(y*y).sum()
        relevant=np.isin(np.arange(6)+p[:,None]-phase[:,None],pair)
        mag=np.abs(w[settled])
        share=(relevant[settled]*mag).sum()/mag.sum()
        return dict(saved=saved,share=share,weight=mag.mean(0).tolist())
    offsets=chosen[settled]-phase[settled]
    hist=np.bincount(offsets+5,minlength=11)/len(offsets)
    return dict(seed=seed,slots=pair.tolist(),shift=int(hist.argmax()-5),fraction=hist.max(),
                exact=hist[5],actual=replay(chosen,0),oracle=replay(phase,0),lagged=replay(chosen,1))


def summarize(d):
    return [examine(seed,d) for seed in SEEDS]


if __name__=='__main__':
    data={d:summarize(d) for d in DOMAINS}
    for d,rows in data.items():
        for row in rows:
            if row['exact']<.10: print(d,row)
        print(d,'mean',np.round([[np.mean([r[k][m] for r in rows]) for m in ('saved','share')]
                                for k in ('actual','oracle','lagged')],3))
    (BASE/'diagnostic.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
