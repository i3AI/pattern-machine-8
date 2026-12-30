from report import *
import re
html=(BASE/'report.html').read_text()
a=json.loads(re.search('id="records">(.*?)</script>',html).group(1))
assert a['names']==NAMES and len(a['runs'])==24
for i,r in enumerate(a['runs']):
    s=load(i);n=cfg(i)[1]
    for k in ('p','t','x','y'):
        np.testing.assert_allclose(r[k],s['live'+('' if k=='t' else k)],atol=5.001e-7,rtol=0)
    for j,examples in enumerate(r['trials']):
        assert len(examples)==5
        for q,t in enumerate(examples):
            b=t['b'];g=t['r'];e=(g+1)%(n//16);h=np.flatnonzero(POS==b)[0]
            np.testing.assert_allclose(t['v'],s['pred'][j,:,:,b,e,0],atol=5.01e-7,rtol=0)
            np.testing.assert_array_equal(np.array(t['sl'],float),s['slopes'][j,:,:,h,g])
            np.testing.assert_array_equal(t['lab'],s['label'][j,h,g])
            assert t['cur']==s['stream'][j,b,16*e]
            if q>=3:
                err=(s['pred'][j,q-3,4,64:,:,0]-s['stream'][j,65:,::16])**2
                assert err[b-64,e]==err[POS[4:]-64].max()
for n in ['16','80']:
    for t in ['Near','Far']:
        z=Z[n]['scores']['Four later '+t];d=D[n][t]
        for m in range(8):
            np.testing.assert_allclose(np.add(d['centered'][m]['values'],d['bias'][m]['values']),z['mse'][m]['values'])
print('360 matched examples, 144 adverse selections, 2880 live forecasts and exploratory identities verified')
