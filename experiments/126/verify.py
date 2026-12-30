from score import *
import re
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and len(payload['runs'])==36
for i,r in enumerate(payload['runs']):
    x,kind=world(i);a=load(i);t=a['time']
    eq=lambda v,w:np.testing.assert_allclose(v,w,rtol=0,atol=5.01e-7)
    eq(np.array(r['terms'])[:,:,0],a['examples'][7,:,:16])
    np.testing.assert_allclose(np.sum(r['terms'],axis=2),a['examples'][0,:,:16],atol=4e-6,rtol=0)
    eq(r['kind'],kind)
    for k,e in enumerate(r['evidence']):
        b=e['block'];assert b==t[k]//32-(2 if k%5==4 else 0)
        eq(e['gain'],a['strength'][0,b,:4])
        eq(e['cost'],a['trial'][b,:4]/128)
        eq(e['next'],(a['alternate'][b+1,:4]-a['trial'][b+1,:4,0])/128)
    L=kind.shape[1]
    active=list(range(L));guest=list(range(L,2*L));hist={}
    for b,order in enumerate(a['order'][:,:L]):
        j=np.searchsorted(cut(i)[1:]//32,b,side='right')
        for e in r['evidence']:
            if b==e['block']:
                for site in range(4):
                    eq(np.array(e['who'])[:,site],[active[site],guest[site],*hist.get(guest[site],[-1,-1,-1])])
        for s in range(L):
            if a['strength'][0,b,s]:active[s],guest[s]=guest[s],active[s]
            hist[active[s]]=[b,s,3 if j%2 else kind[j//2,s]]
        guest=[guest[u] for u in order]
    eq(r['t'],t);eq(r['x'],x[t,:16]);eq(r['y'],x[t+1,:16])
    eq(r['p'],a['examples'][:,:,:16])
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        raw=j in (1,3,5,6)
        d=a['loss']
        for b,start in enumerate(range(lo,hi,512)):
            eq(np.array(r['curve'][j])[:,b],d[:,start//32:start//32+16].sum(1)/x.shape[1]/(511 if start+512==hi else 512))
print('Verified block charges, forecasts and curves')
