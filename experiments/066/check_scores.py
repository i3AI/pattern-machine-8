from run import *
import json
z=json.loads((BASE/'summary.json').read_text())
counts=np.random.default_rng(866).choice(16,(20000,16))
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def confirm(x,a):
    q=np.quantile(np.mean(x[counts],1),[.025,.975])
    check([np.mean(x),*q,sum(x>0),np.median(x),min(x),86600+x.argmin()],a)
for d,c in JOBS:
    tab=z[c+str(d)]
    assert len(tab)==25
    loss=np.stack([load(s,d,c)['loss'] for s in SEEDS])
    check(np.array(tab['curve']).T,[b.mean(axis=(0,1)) for b in np.split(loss,72,axis=1)])
    for win,start,stop in [('Before',1024,1536),('Changed',1536,3584),('Immediate',1536,1664),
                           ('Settled',3072,3584),('Return',3584,4608),('Late',4096,4608)]:
        for j,metric in enumerate(METRICS):
            key=win+metric
            rec=tab[key]
            x=loss[:,start:stop,:,j].mean(1)
            check(x,rec['raw'])
            rows=dict(zip(MODELS,x.T))
            for name,v in rows.items():confirm(v,rec['stats'][name])
            assert len(rec['diff'])==48
            for name,val in rec['diff'].items():
                l,r=name.split('-')
                confirm(rows[l]-rows[r],val)
            if key in ['ChangedCost','LateCost']:
                v=rows['Idle']-rows['Known']
                assert np.percentile(v[counts].mean(1),2.5)>0
    print(c,d,'verified',flush=True)
