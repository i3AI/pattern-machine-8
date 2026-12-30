"""Check compact offline data against archived arrays and scores."""
from score import *
payload=json.loads((BASE/'report.html').read_text().split('<script id="data" type="application/json">')[1].split('</script>')[0])
assert payload['names']==NAMES
def match(x,y):
    np.testing.assert_allclose(x,y,atol=5.01e-7,rtol=0)
for k in range(8):
    a=group(k)
    cases=payload['samples'][str(k)]
    assert len(cases)==16
    for i,z in enumerate(cases):
        for field in z:
            match(z[field],a[field][i])
        assert len(z['times'])==10 and z['times'][:8]==[1504,1536,2176,2815,2816,2944,3456,4095]
    v=payload['brief'][str(k)]
    match(v['raw'],a['cost'][:,22:].mean(1))
    for name in ['cost','effect','both']:
        match(v['curves'][name],a[name].mean(0))
print('8 settings, 128 histories, 1280 examples and all curves checked')
