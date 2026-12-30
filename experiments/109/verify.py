from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==24
z=json.loads((BASE/'summary.json').read_text())
for i,r in enumerate(payload['runs']):
    k,n=cfg(i);a=load(i)
    for key in ('t','x','y','p','muted'):
        np.testing.assert_allclose(r[key],a[key],atol=5.01e-7,rtol=0)
    for key in ('actual','predicted','past'):
        np.testing.assert_allclose(r[key],[v['values'][k]*1e6 for v in z[str(n)]['Proposal'][key]],rtol=0,atol=5.01e-7)
    t=a['t'][-6:]
    idx=np.searchsorted(MUTE,t//64)
    assert np.all(MUTE[idx]==t//64)
    nx=a['x'].shape
    assert nx==(34,3)
    effects=(a['muted'][0,:,0]-a['y'][-6:,0])**2-(a['p'][0,-6:,0]-a['y'][-6:,0])**2
    assert np.all(effects[::2]>=effects[1::2])
print('Verified all examples and proposal data')
