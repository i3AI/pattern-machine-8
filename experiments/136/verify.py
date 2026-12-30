from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.1e-7)
    vectors=a['frames'].reshape(20,3,3,64)[:,:,:2]
    eq(r['axis']['axis'],(vectors[...,36]+vectors[...,52])**2/2)
    eq(r['axis']['lead'],[a['H'][j,1,0]==a['H'][j,0,1] and (a['H'][j,1:,0]==a['H'][j,:-1,1]).all() for j in (0,1)])
    eq(r['t'],t);eq(r['reg'],a['regions'][t//1024,:8])
    eq(r['samples'],a['samples'][:,:,:8,:].transpose(1,0,2,3))
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        slow=j in (1,4,7);stride=16384 if j>=11 else 4096 if slow else 1024
        for b,start in enumerate(range(lo,hi,stride)):
            ix=slice(start//1024,(start+stride)//1024)
            stat=a['score'][ix,:,3:8:4] if j>=11 else a['score'][ix,:,3:4] if slow else a['score'][ix,:,:5]
            for d,column in enumerate([0,5,6]):
                e=stat[:,:,:,column].sum((0,2))/stat[:,:,:,4].sum((0,2))
                eq(np.array(r['curve'][j][d])[:,b],1e6*(e[1]-e) if d!=2 else e*100)
print('All samples and curves agree')
