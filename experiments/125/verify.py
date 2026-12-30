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
        idx=a['order'][b,:4];g=a['strength'][0,b,:4]
        eq(e['gain'],g);eq(e['peer'],idx)
        eq(e['coef'][0],a['trial'][b,:4]*np.array([2,1])/128)
        step=a['offers'][b,idx]-a['offers'][b,:4]
        for j in range(4):
            r0=slice(4*j,4*j+4)
            at=np.arange(32)+(b+1)*32
            X=np.column_stack((x[at,r0],x[at-1,r0],np.ones(32)))
            err=x[at+1,r0]-X@a['offers'][b+1,j].T
            d=X@step[j].T
            eq(e['coef'][1][j],[2*((err+g[j]*d)*d).mean(),(d*d).mean()])
    eq(r['t'],t);eq(r['x'],x[t,:16]);eq(r['y'],x[t+1,:16])
    eq(r['p'],a['examples'][:,:,:16])
    for j,(lo,hi) in enumerate(zip(cut(i),cut(i)[1:])):
        raw=j in (1,3,5,6)
        d=a['loss']
        for b,start in enumerate(range(lo,hi,512)):
            eq(np.array(r['curve'][j])[:,b],d[:,start//32:start//32+16].sum(1)/x.shape[1]/(511 if start+512==hi else 512))
print('Verified block charges, forecasts and curves')
