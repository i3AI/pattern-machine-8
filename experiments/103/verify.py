from report import *
import re
s=(BASE/'report.html').read_text()
data=json.loads(re.search('id="records">(.*?)</script>',s).group(1))
def compact(a):
    if isinstance(a,dict):return {k:compact(v) for k,v in a.items()}
    if isinstance(a,list):return list(map(compact,a))
    return round(a,6) if isinstance(a,float) else a
assert data['z']==compact(Z)
assert data['locks']==json.loads((BASE/'arrest.json').read_text())
for i,r in enumerate(data['s']):
    a=load(i)
    for k in ('p','x','y','t'):np.testing.assert_allclose(r[k],a[k],atol=5.01e-7,rtol=0)
    f=np.unpackbits(a['fire'],axis=1)
    for q,t in enumerate([0,48960,102208,155456]):
        b=np.zeros_like(f[:,t:t+192])
        for m,mat in enumerate(r['raster'][q]):
            for j,row in enumerate(mat):b[m,row,j]=1
        np.testing.assert_array_equal(b,f[:,t:t+192])
print('Verified 26460 forecasts and 864 schedules against raw records')
