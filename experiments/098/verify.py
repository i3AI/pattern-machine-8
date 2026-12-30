from score import *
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
check(p['mixture'],json.loads((BASE/'mixture.json').read_text()))
assert p['fork']==FORK and len(p['s'])==48
for i,u in enumerate(p['s']):
    f=read(i);r=load(i);t=u['t']
    x=world(*divmod(i,2))[0]
    check(u['x'],x[A+np.array(t),0])
    check(u['inputs'],r['inp'][t])
    check(u['pol'],r['pol'][0]);check(u['target'],x[A+1+np.array(t),0])
    check(u['pred'],f['p'][:,t].T)
    check(u['live'],r['far'][:,t].T)
    check(u['dates'],r['dates'][f['choice'][:,0]])
    check(u['pair'],r['dates'][f['pair']])
    errors=(f['p'][:,512:-1]-x[A+513:E,0])**2
    check(u['err'],errors.mean(1))
    check(t[:4],512+np.argmax([errors[6]-errors[0],errors[7]-errors[0],errors[0],errors[0]-errors[4]],axis=1))
print('Verified embedded measurements, 10560 forecasts and 384 archived states')
