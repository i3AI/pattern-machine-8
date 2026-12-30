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
    for stage,examples in enumerate(r['trials']):
        for b in examples:
            t=int(np.flatnonzero(a['origin']==b['t'])[0]);g=b['group']
            assert t//160==stage//2 and (t%160>=32)==(stage%2==1)
            np.testing.assert_array_equal(a['label'][t,g,:4],b['lab'])
            h=a['cases'][:,t,g]
            raw=np.column_stack([h[:,j,k] for j,k in [(0,1),(2,1),(4,1),(4,4)]])
            delta=np.column_stack([(h[:,j,k+1]-h[:,j,k+2])/2 for j,k in [(0,1),(2,1),(4,1),(4,4)]])
            np.testing.assert_array_equal(np.column_stack([raw,delta]),np.array(b['v'],float))
            assert b['miss']==bool((abs(raw[0,2])>abs(raw[0,3]))!=(b['lab'][2]>0))
print('Verified 12600 live predictions and 511 paired intervention examples')
