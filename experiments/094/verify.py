from run import *
import json
html=(BASE/'report.html').read_text()
u=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
def match(a,b):
    np.testing.assert_allclose(a,b,atol=5.01e-7,rtol=0)
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    else:match(a,b)
compare(u['z'],json.loads((BASE/'summary.json').read_text()))
assert u['names']==NAMES
for n in SIZES:
    for k in range(12):
        a=load(k,n)
        for o in range(2):
            z=u['s'][f'{n}-{k}-{o}']
            t=np.array(z['t'])
            x=experience(k,o)
            for j in range(4):
                b=j*8192
                ix=np.arange(b,b+8191)
                delta=[(a[f'ex{o}'][i,ix,0]-x[ix+1,0])**2 for i in [0,4]]
                assert list(t[j*6:j*6+6]-b)==[0,63,127,4095,8190,np.argmax(delta[0]-delta[1])]
            match(z['obs'],x[t]);match(z['y'],x[t+1,0])
            match(z['code'],a[f'log{o}'][t//64,0])
            match(z['peer'],a['edge'][0])
            match(z['pred'],a[f'ex{o}'][:,t,0].T)
            match(z['msg'],a[f'ex{o}'][:,t,1].T)
print('1728 selected origins and 13824 prediction rows matched')
