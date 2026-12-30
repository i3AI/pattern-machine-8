from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==24
for i,r in enumerate(payload['runs']):
    x,_,_=world(i);a=load(i);c=cut(i)
    def eq(v,w):np.testing.assert_allclose(v,w,rtol=0,atol=.000000501)
    for j,(l,h) in enumerate(zip(c,c[1:])):
        for v,t in zip(r[j],(l,(l+h)//2,h-1),strict=True):
            assert v['t']==t
            times=t*512+np.array([0,63,64,510])
            eq(v['order'],a['at'][:,t]);eq(v['x'],x[times,:4]);eq(v['y'],x[times+1,:4])
            eq(v['move'],a['flags'][:,t].sum(1));eq(v['pred'],a['examples'][:,t])
            eq(v['loss'],a['loss'][:,8*t:8*t+8].sum(1)/(512-int(t+1==h))/x.shape[1])
    if i==1:assert r[0][2]['pred'][0][2][0]>0 and r[0][2]['y'][2][0]<0
print('Verified placements, transfers, measurements and failure example')
