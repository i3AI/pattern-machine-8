from score import *
from run import run, generate, EVENTS, H
from pm8.votes import Council

summary=json.loads((BASE/'summary.json').read_text())
for domain in DOMAINS:
    data=load(domain)
    assert summary[domain]==summarize(data)
    for seed,v in data.items():
        mass=np.array(v['weights'])
        source=np.array(v['source'])
        assert np.all(mass>=0) and sorted(np.bincount(source))==[1,1,5]
        np.testing.assert_allclose(mass.sum(),1)
        cov=np.array(v['cov'])
        g=(cov+np.eye(7)*np.trace(cov)*.001/7)@mass
        assert min(g)>mass@g-1e-8
        c=v['cases']
        for key,row in c.items():
            if key!='turn': assert row['target']==c['clean']['target']
            assert len(row['messages'])==48
            for a,r in row['models'].items():
                assert np.isfinite(r['later']).all() and len(r['later'])==48
                errors=np.square(np.array(r['pred'])-row['target']).sum(1)/v['scale']
                assert np.all(errors<=58*np.asarray(r['later'])+1e-8)
        assert np.array_equal(np.array(c['copies']['messages'])[:,source!=seed%3],np.array(c['clean']['messages'])[:,source!=seed%3])
        assert np.array_equal(np.array(c['copies']['messages'])[:,source==seed%3],np.array(c['turn']['messages'])[:,source==seed%3])
    assert run(80400,domain)==data[80400]
    print(domain,'20 records, matched controls, simplex optimality and replay passed')
rng=np.random.default_rng(4)
x=rng.normal(size=(1000,7,2))
y=rng.normal(size=x.shape)
m=Council(x,slice(0,400),slice(400,700))
def predict():
    agree,v=m.prepare(x,y)
    return m.pool(agree,v,m.weight,True)[0]
before=predict()
x[853:]=y[853:]=1.
after=predict()
assert np.array_equal(before[:848],after[:848]) and not np.array_equal(before,after)
perm=np.array([0,4,3,1,5,2,6])
new=Council(x[:,perm],slice(0,400),slice(400,700))
np.testing.assert_allclose(new.weight,m.weight[perm],atol=1e-8)
print('Causal prefix and candidate permutation checks passed')
