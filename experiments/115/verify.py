from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x,_,_=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    eq(r['t'],t);eq(r['x'],x[t,:4]);eq(r['y'],x[t+1,:4])
    eq(r['p'],a['examples'][:,:,:4]);eq(r['q'],a['cutexamples'][:,:,:4])
    eq(r['levels'],a['levels'][:,t//32,:]/(32*x.shape[1]))
    if i==2:
        assert abs(r['p'][0][4][0]-r['y'][4][0])>.5
        assert abs(r['p'][0][-1][0]-r['y'][-1][0])>.6
print('Verified measured block charges and matched trials')
