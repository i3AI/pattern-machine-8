from score import *
import re
from twins import measures
page=(BASE/'report.html').read_text()
payload=json.loads(re.search('<script type="application/json" id="records">(.*?)</script>',page).group(1))
assert payload['names']==NAMES and payload['visits']==VISITS and len(payload['runs'])==24
d=json.loads((BASE/'diagnosis.json').read_text())
for j,n in enumerate(['16','80']):
    with np.load(BASE/f'twins{n}.npz') as f:twins=dict(f)
    for i in range(j,24,2):
        r=payload['runs'][i];a=load(i);k=i//2
        for key in ('x','y','p','t','cutp'):
            np.testing.assert_allclose(r[key],a[key],rtol=0,atol=5.01e-7)
        for key in twins:
            np.testing.assert_allclose(r[key],twins[key][k,:,:,:,0,0].transpose(2,1,0),rtol=0,atol=5.01e-7)
        target=twins['actual'][k]
        pred=twins['pred'][k]
        for m in range(4):
            p=pred[:,:,m].reshape(64,2,-1)
            y=target[:,:,m].reshape(64,2,-1)
            vals=dict(own=np.mean((y-p)**2),other=np.mean((y[:,[1,0]]-p)**2),power=np.mean(y*y),
                variation=y.var(axis=0).mean(),centered=(y-p).var(axis=0).mean())
            vals['offset']=np.mean(y.mean(axis=0)**2)/vals['power']
            vals['gap']=vals['other']-vals['own']
            vals['divergence']=np.mean((y[:,0]-y[:,1])**2)/(2*vals['power'])
            for key,v in vals.items():np.testing.assert_allclose(v,d[n][key][m]['values'][k],atol=1e-12,rtol=1e-12)
print('Verified all examples and paired trajectories')
