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
assert len(p['s'])==48
for i,v in enumerate(p['s']):
    a=load(i)
    for key in ('t','x','y'):check(v[key],a[key])
    check(v['p'],a['p'].transpose(1,2,0))
    check(v['pol'],a['pol'][0])
    for q,k in [('source','source'),('target','observed'),('local','local'),('u','u')]:
        check(v[q],a[k][::16])
    check(v['answer'],a['table'][:,::16].transpose(1,0,2))
print('Verified 51840 matched forecasts, 82944 intervention forecasts and embedded scores')
