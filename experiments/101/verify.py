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
    for j,b in enumerate(v['blocks']):
        check(v['routes'][j],a['ports'][:,b])
        check(v['impact'][j],a['stats'][0,b,4]/(64*n))
        visit=j//6*2; assert edges[visit]<=b<edges[visit+1]
        end=b==edges[visit+1]-1
        check(v['error'][j],(a['loss'][:,b,2]-a['cross'][:,visit,2]*end)/(64-int(end)))
print('Verified 27720 live forecasts, 4320 wiring snapshots and embedded scores')
