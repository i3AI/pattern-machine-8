from run import *
import json
p=json.loads((BASE/'report.html').read_text().split('id="data">')[1].split('</script>')[0])
assert p['names']==NAMES
def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:check(x[k],y[k])
    elif isinstance(x,list) and isinstance(x[0],dict):
        assert len(x)==len(y)
        for u,v in zip(x,y):check(u,v)
    else:np.testing.assert_allclose(x,y,rtol=0,atol=5.01e-7)
check(p['z'],json.loads((BASE/'summary.json').read_text()))
check(p['r'],json.loads((BASE/'swap.json').read_text()))
assert len(p['s'])==48
for i,b in enumerate(p['s']):
    a=load(i)
    for key in ('obs','y','ref'):check(b[key],a[key][:,[0,6,5]])
    check(b['t'],a['t'])
    check(b['pred'],a['examples'][...,0].transpose(1,2,0))
print('Verified scores, swap records and 48,384 predictions')
