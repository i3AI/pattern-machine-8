import numpy as np
from run import run, phases, EVENTS, H, BASE
from score import load, summary
from pm8.evidence import Evidence
import json

data=load()
assert summary(data)==json.loads((BASE/'summary.json').read_text())
for seed,d in data.items():
    s,s1=phases(seed)
    assert np.array_equal(s[EVENTS[:,None]+np.arange(-48,0)],s1[EVENTS[:,None]+np.arange(-48,0)])
    c=d['cases']
    assert all(len(rows)==48 for rows in c.values())
    for j,(private,world,common) in enumerate(zip(c['private'],c['world'],c['common'])):
        k=private['view']
        assert private['inputs'][k]==world['inputs'][k]
        assert private['local_alarm']==world['local_alarm']
        assert world['inputs']==common['inputs'] and world['guess']==common['guess']
        assert world['target']!=common['target'] and private['target']==common['target']
        for case in c:
            v=c[case][j]
            a=s1 if case in ('world','both') else s
            angle=a[EVENTS[j]+24+H]
            np.testing.assert_allclose(v['target'],[np.cos(angle),np.sin(angle)])
            if v['trace'] is not None:
                loss=np.array(v['trace'])
                np.testing.assert_allclose(loss[:,24],np.sum((np.array(v['guess'])-v['target'])**2,axis=1))
                np.testing.assert_allclose(v['early'],loss[:,:6].mean(1))
                np.testing.assert_allclose(v['later'],loss[:,6:].mean(1))
assert run(80300)==data[80300]
rng=np.random.default_rng(12)
x=rng.normal(size=(600,3,2))
y=rng.normal(size=x.shape)
model=Evidence(x,y,slice(0,150),slice(150,300))
before=model.evaluate(x,y)
x[453:]=0
y[453:]=0
after=model.evaluate(x,y)
for a,b in zip(before,after):
    assert np.array_equal(a[:453-17],b[:453-17])
print('All matched pairs, targets, saved traces, summaries, causal prefix and 80300 replay passed.')
