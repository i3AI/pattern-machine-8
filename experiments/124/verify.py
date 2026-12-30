from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    eq(np.array(r['terms'])[:,:,0],a['examples'][8,:,:4])
    np.testing.assert_allclose(np.sum(r['terms'],axis=2),a['examples'][0,:,:4],atol=4e-6,rtol=0)
    for k,d in r['context'].items():
        u=t[int(k)]//512;j=int(k)//5;start=cut(i)[j]//512
        assert d['frame']==u-start
        eq(d['retained'],a['retained'][:,u])
        eq(d['s'],a['states'][:,16*u:16*(u+1)].transpose(0,2,1))
        eq(d['actual'],signs(i,j)[512*(u-start):512*(u-start+1)].reshape(16,32,2).mean(1).T)
    eq(r['t'],t);eq(r['x'],x[t,:4]);eq(r['y'],x[t+1,:4])
    eq(r['p'],a['examples'][:,:,:4])
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        raw=j in (1,3,5,6)
        d=a['loss']
        for b,start in enumerate(range(lo,hi,512)):
            eq(np.array(r['curve'][j])[:,b],d[:,start//32:start//32+16].sum(1)/x.shape[1]/(511 if start+512==hi else 512))
print('Verified block charges, forecasts and curves')
