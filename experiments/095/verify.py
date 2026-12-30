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
for d in D:
    for k in range(20):
        a=load(k,d)
        for o in range(2):
            b=p['s'][f'{d}-{k}-{o}']
            check(b['code'],a[f'code{o}'][0,:,-d:])
            check(b['pick'],a['select'][0])
            check(b['t'],a[f't{o}']);check(b['x'],a[f'obs{o}'][:,0])
            check(b['target'],a[f'y{o}']);check(b['ex'],a[f'ex{o}'].transpose(1,0,2))
print('Verified 2520 origins, 22680 forecasts and 46080 paths against runs')
