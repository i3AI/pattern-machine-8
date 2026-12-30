"""Replay, independently recover event origins and reader forecasts, check counterfactuals."""
from copy import deepcopy
import json,sys
import numpy as np
from run import BASE,B,K,SEEDS,DOMAINS,SPEEDS,MODELS,world,Circuit,block,simulate
from score import load,summarize,LOCAL,TIMING
from diagnose import diagnose

def check(s,d):
    common=None
    diagnostic=json.loads((BASE/'diagnostic.json').read_text())
    np.testing.assert_allclose(diagnose(s,d),diagnostic['results'][d][s-81700],rtol=1e-12)
    for speed,replay in simulate(s,d):
        w=world(s,d,speed)
        r=load(s,d,speed)
        assert r['seed']==s
        for key,v in replay.items():
            np.testing.assert_array_equal(v,r[key])
        if common is not None:
            for k in ('pred','y','b','pulses','x','feedback','z','onset'):
                np.testing.assert_array_equal(r[k][:2*B],common[k][:2*B])
        common=r
        assert np.isfinite(r['pred']).all() and (r['pulses'][:,4]==r['onset']).all()
        assert (r['pulses'][:,2]==(np.arange(5*B)%8==0)).all()
        edges=np.flatnonzero(w['onset'])
        a=np.diff(edges)
        lo,hi=(3,4) if speed=='fast' else (14,18)
        assert np.all(np.where(edges[:-1]<K*B,(a>=6)&(a<=10),(a>=lo)&(a<=hi)))
        loss=np.square(r['y'].astype(float)[:,None]-r['pred']).reshape(5,B,len(MODELS),2).sum((1,3))/2
        np.testing.assert_allclose(loss,r['loss'][-5:],rtol=1e-6)
        # Construct local vectors and gated readouts independently at both ends of the test.
        c=Circuit(w['x'][:B])
        for j in range(1,K+3):
            if j<K:
                block(c,w,j)
                continue
            i=j*B
            t=slice((j-8)*B,(j-7)*B)
            reader=c.readers['change']
            p=r['pulses'][t,0].astype(int)
            # Check the feedback is held in silence across refits.
            indices=np.where(p==0)[0]+t.start
            np.testing.assert_array_equal(r['feedback'][indices],r['feedback'][indices-1])
            for k,weights in ((0,reader.weights),(-1,c.first),(TIMING,c.readers['timing'].weights)):
                now=np.column_stack([w['b'][i-l:i+B-l] for l in range(6)]+
                                    [w['y'][i-l:i+B-l] for l in range(1,7)])
                if k!=TIMING:
                    now=np.column_stack((now,r['feedback'][t]))
                check_y=np.einsum('ni,nij->nj',np.column_stack((now,np.ones(B))),np.stack(weights)[p])
                np.testing.assert_allclose(r['pred'][t,k],check_y,atol=1e-6)
            if j==K:
                altered={key:v.copy() for key,v in w.items()}
                cut=873
                altered['y'][i+cut:]+=3
                altered['x'][i+cut+1:]*=-1
                altered['b'][i+cut+1:]+=4
                altered['onset'][i+cut+1:]=~altered['onset'][i+cut+1:]
                perturbed=block(deepcopy(c),altered,j)
                # Changing only the oracle signal must leave all ordinary methods identical.
                blind=dict(w,onset=~w['onset'])
                changed=block(deepcopy(c),blind,j)
            result=block(c,w,j)
            if j==K:
                np.testing.assert_array_equal(perturbed['pred'][:cut+1],result['pred'][:cut+1])
                ids=np.arange(len(MODELS))!=4
                np.testing.assert_array_equal(changed['pred'][:,ids],result['pred'][:,ids])
                assert (changed['pred'][:,4]!=result['pred'][:,4]).any()
            np.testing.assert_array_equal(result['pred'].astype('f'),r['pred'][t])


if __name__=='__main__':
    if len(sys.argv)>1:
        for d in DOMAINS:
            check(int(sys.argv[1]),d)
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==80
        results=json.loads((BASE/'summary.json').read_text())['results']
        for d in DOMAINS:
            for v in SPEEDS:
                a=results[d][v]
                assert a==json.loads(json.dumps(summarize(d,v)))
                assert a['passed']==(d!='signs' or v!='fast')
                gap=[]
                for seed in SEEDS:
                    r=load(seed,d,v)
                    y=r['y'][2*B:3*B,None].astype(float)
                    sse=((r['pred'][2*B:3*B]-y)**2).sum((0,2))
                    gap.append((sse[TIMING]-sse[0])/sse[LOCAL])
                np.testing.assert_allclose(np.mean(gap),a['margins']['timing'][0],atol=1e-7)
        print('80 records, summaries, independent forecast gains and gates verified')
