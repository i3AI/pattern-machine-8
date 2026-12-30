"""Compare every compact payload with the archived audit evidence."""
from score import *
payload=json.loads((BASE/'report.html').read_text().split('<script id="data" type="application/json">')[1].split('</script>')[0])
assert payload['names']==NAMES
def match(x,y):
    np.testing.assert_allclose(x,y,atol=5.01e-7,rtol=0)
import run
for k in range(24):
    run.BASE=HERE if k<12 else HERE/"repeat"
    a=group(k%12)
    cases=payload['samples'][str(k)]
    assert len(cases)==16
    for i,z in enumerate(cases):
        for field in z:
            match(z[field],a[field][i])
        assert len(z['times'])==10 and z['times'][:8]==[1504,1536,2176,2815,2816,2944,3456,4095]
    v=payload['brief'][str(k)]
    match(v['raw'],a['cost'][:,27:].mean(1))
    for name in ['cost','effect','helperCost']:
        match(v['curves'][name],a[name].mean(0))
print('24 settings, 384 histories, 3840 examples and all curves checked')
