from report import *
import re
html=(BASE/'report.html').read_text()
data=json.loads(re.search('id="records">(.*?)</script>',html).group(1))
assert data['names']==NAMES and len(data['runs'])==24
for i,r in enumerate(data['runs']):
    a=load(i)
    for k in ('p','x','y','t'):np.testing.assert_allclose(r[k],a[k],atol=5.01e-7,rtol=0)
    assert len(r['trials'])==18
    for j,t in enumerate(r['trials']):
        idx=t['idx'];b,g,d,w,_=a['spec'][idx]
        assert list(map(t.get,['b','r','d','w']))==[b,g,d,w]
        assert d==4+4*((j//3)%2) and CUT[j//6*2]*64<=b<CUT[j//6*2+1]*64
        np.testing.assert_array_equal(t['lab'],a['label'][idx])
        np.testing.assert_allclose(t['y'],a['cases'][:,idx,:8],atol=5.01e-7,rtol=0)
        np.testing.assert_allclose(t['reset'],a['cases'][[0,5],idx,8:16],atol=5.01e-7,rtol=0)
        if j%3==2:
            end=CUT[j//6*2+1]*64
            lab=a['label']
            selected=(a['spec'][:,2]==d)&(a['spec'][:,0]<end)&(a['spec'][:,0]>=end-2048)
            v=np.argmax((lab[:,None,:3]==pairs).all(-1),1)
            err=(a['cases'][0,np.arange(len(lab)),v]-lab[:,3])**2
            assert err[idx]==err[selected].max()
for n in ('small','large'):
    for k,v in D[n].items():
        np.testing.assert_allclose(v['mean'][1],[u['mean'] for u in Z[n][k+' late']['I']],atol=1e-13)
print('Verified 432 probe tables, including 144 failure selections, and 34,560 live forecasts')
