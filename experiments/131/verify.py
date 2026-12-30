from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    eq(r['orders'],a['orders']);eq(r['groups'],a['groups']);eq(r['t'],t);eq(r['reg'],a['regions'][:,:8])
    eq(r['samples'],a['samples'][:,:,:8].transpose(1,0,2,3))
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        slow=j in (2,5,6,7);stride=4096 if slow else 512
        for b,start in enumerate(range(lo,hi,stride)):
            ix=slice(start//512,(start+stride)//512)
            stat=a['score'][ix,:,3:4] if slow else a['score'][ix]
            e=stat[:,:,:,0].sum((0,2))/stat[:,:,:,3].sum((0,2))
            eq(np.array(r['curve'][j])[:,b],e[1]-e)
print('All samples and curves agree')
