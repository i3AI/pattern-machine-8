from report import *
import re
s=(BASE/'report.html').read_text()
data=json.loads(re.search('id="records">(.*?)</script>',s).group(1))
def compact(a):
    if isinstance(a,dict):return {k:compact(v) for k,v in a.items()}
    if isinstance(a,list):return list(map(compact,a))
    return round(a,6) if isinstance(a,float) else a
assert data['z']==compact(Z)

for i,r in enumerate(data['s']):
    a=load(i)
    for k in ('p','x','y','t'):np.testing.assert_allclose(r[k],a[k],atol=5.01e-7,rtol=0)
    q=np.array([a['diag'][:,t:t+32].sum((1,2)) for t in (0,32,64)])
    np.testing.assert_allclose(r['diag'],(q[:,1:]/q[:,:1]).swapaxes(0,1),atol=5.01e-7,rtol=0)
print('Verified 37800 predictions and 432 projection views against raw records')
