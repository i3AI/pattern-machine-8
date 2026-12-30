from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x,kind,*_=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    ids=np.r_[0:4,x.shape[1]//2:x.shape[1]//2+4]
    eq(r['ids'],ids);eq(r['t'],t);eq(r['y'],x[t][:,ids])
    eq(r['kind'],kind[ids[::4]//4])
    eq(r['coin'],a['coin'][:,ids[::2]//2])
    eq(r['samples'],a['samples'][:,:,:6,ids])
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        for b,start in enumerate(range(lo,hi,512)):
            sl=slice(start//32,start//32+16)
            eq(np.array(r['curve'][j])[:,b],a['totals'][:,sl,:,1].sum((1,2))/a['count'][sl].sum())
print("Inputs, outcomes, bids and curves verified")
