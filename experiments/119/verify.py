from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x,_=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    for m in range(6):
        for k,b in enumerate(t):
            lab=r['layout'][m][k]
            if k//5 not in CONTROL:assert lab=='';continue
            L=a['links'][m,b//512].astype(int)
            order=[2*len(L)//2-4,2*len(L)//2-3];n=len(L)//2
            while order[0]>=n:order=[child for site in order for child in L[2*(site-n):2*(site-n)+2]]
            assert lab==''.join('AB'[u//(n//2)] for u in perm(i,k//5)[order])
    eq(r['t'],t);eq(r['x'],x[t,:4]);eq(r['y'],x[t+1,:4])
    eq(r['p'],a['examples'][:,:,:4]);eq(r['q'],a['cutexamples'][:,:,:4])
    eq(r['levels'],a['levels'][:,t//32,:]/(32*x.shape[1]))
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        raw=j in (1,3,5,6)
        d=a['loss'] if raw else a['axes'].sum(-1)
        for b,start in enumerate(range(lo,hi,512)):
            eq(np.array(r['curve'][j])[:,b],d[:,start//32:start//32+16].sum(1)/(x.shape[1] if raw else 2)/(511 if start+512==hi else 512))
print('Verified block charges, forecasts and curves')
