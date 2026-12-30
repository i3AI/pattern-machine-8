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
assert p['vis']==VIS and p['cut']==CUT.tolist()
assert len(p['s'])==24
count=0
for i,b in enumerate(p['s']):
    a=load(i)
    for key in ('x','y','t'):check(b[key],a[key])
    check(b['p'],a['p'].transpose(1,2,0))
    idx=np.flatnonzero(a['stats'][0,:,6])
    check([v['b'] for v in b['changes']],idx)
    for v,k in zip(b['changes'],idx):
        check(v['date'],a['pick'][0,k,:,0])
        check(v['val'],[*a['stats'][0,k,3:6],a['stats'][0,k+1,1]])
        count+=1
assert count==661
print('Embedded data verified, 59,904 forecasts, 661 changes')
