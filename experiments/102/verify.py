from score import *
import json
p=json.loads((BASE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
assert p['names']==NAMES
def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:check(x[k],y[k])
    elif isinstance(x,list) and isinstance(x[0],(list,dict)) and isinstance(y,list):
        assert len(x)==len(y)
        for u,v in zip(x,y):check(u,v)
    else:np.testing.assert_allclose(x,y,rtol=0,atol=5.01e-7)
check(p['z'],json.loads((BASE/'summary.json').read_text()))
assert len(p['s'])==24
for i,v in enumerate(p['s']):
    a=load(i);n=cfg(i)[1];edges=cuts(n)
    for key in ('t','x','y'):check(v[key],a[key])
    check(v['p'],a['p'].transpose(1,2,0))
    check(v['cases'],a['cases'])
    check(v['pairs'],a['pair']*2+1)
    check(v['bid'],a['bids'][0,a['cases'][:,1],a['cases'][:,2]])
    check(v['curve'],a['fork'].mean(3)/64)
    check(v['probes'],a['probe'])
print('Verified 22680 live forecasts and all 1811 sampled offers, including 43464 alternative forecasts and embedded summaries')
