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
check(p['c'],json.loads((BASE/'cue.json').read_text()))
assert p['flip']==FLIP and len(p['s'])==48 and len(p['b'])==12
for i,v in enumerate(p['s']):
    a=load(i)
    for key in ('t','x','y'):check(v[key],a[key])
    check(v['p'],a['p'].transpose(1,2,0))
    check(v['bank'],a['inputs'])
    k,o,d=config(i)
    if o:
        older=load(i-1)
        for w in (2,6):
            y=[]
            for j,r in enumerate((older,a)):
                ix=np.r_[160:192,672:704] if w==[2,6][j] else np.arange(416,448)
                y.append(r['flip'].astype(float)[:,ix].mean(1))
            check(p['b'][k][f'{d}-{w}'],np.mean(y,0))
print('Verified 57,600 forecasts, 48 world profiles and embedded scores')
