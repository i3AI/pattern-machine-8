from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x,kind,*_=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    ids=a["far"][0]*8+np.arange(8);j=a["far"][1]*8+2
    remote=j+int(a["wire"][3,j+1]);eq(r["remote"],remote);eq(r["received"],a["samples"][:,:,0,remote])
    eq(r['ids'],ids);eq(r['t'],t);eq(r['y'],x[t][:,ids])
    eq(r['kind'],kind[ids[::4]//4])
    eq(r['coin'],a['coin'][:,ids[::2]//2])
    eq(r['samples'],a['samples'][:,:,:4,ids])
    eq(r['wire'],a['wire'][:,ids])
    eq(r['credit'],a['samples'][0][:,[5,6,8,9]][:,:,ids])
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        for b,start in enumerate(range(lo,hi,512)):
            sl=slice(start//32,start//32+16)
            z=slice(2,5) if j in (1,3,5) else slice(None)
            eq(np.array(r['curve'][j])[:,b],a['totals'][:,sl,z,0].sum((1,2))/(2*a['count'][sl,z].sum()))
print("Inputs, outcomes, bids and curves verified")
