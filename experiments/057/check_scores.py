from run import *
import json
from itertools import product
from numpy.testing import assert_allclose as check
data=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(857).choice(20,(20000,20))
periods={'Before':slice(1536,2048),'Early':slice(2048,2304),'Late':slice(3584,4096),'Hidden':slice(2048,4096)}
def verify(a,stored):
    lo,hi=np.quantile(a[idx].mean(axis=1),[.025,.975])
    check([a.sum()/20,lo,hi,sum(a>0),np.median(a),min(a),85700+np.argmin(a)],stored,atol=2e-12)
count=0
for c,n in product(CASES,WIDTHS):
    row=data[c+str(n)]
    ref={}
    for r in ['Stable','Swap','Twin']:
        files=[load(s,c,n,'Swap' if r=='Twin' else r) for s in SEEDS]
        for m in ['forecast','cost']:
            field=m if r!='Twin' else 'twin'+m.title()
            tab=row[r][m]
            arr=np.stack([f[field] for f in files])
            ids=[k for k in range(8 if m=='forecast' else K) if k!=6 or r!='Twin']
            if r!='Twin':
                check(tab['curve'],np.array([v.mean((0,1))[ids] for v in np.split(arr,32,axis=1)]).T)
            for p,slice_ in periods.items():
                if p=='Before' and r=='Twin':continue
                result=tab[p]
                per=arr[:,slice_].mean(axis=1)
                check(result['raw'],per[:,ids])
                if r=='Stable':ref[m+p]=per
                if r=='Swap':
                    for key in ['Echo','Full','History']:
                        i=NAMES.index(key)
                        verify(per[:,i]-ref[m+p][:,i],row['penalty'][m+p][key])
                for i in ids:
                    key=NAMES[i]
                    check(result['mean'][key],per[:,i].mean())
                    if i:
                        ci=result['diff'][key]
                        verify(per[:,i]-per[:,0],ci)
                        if r=='Swap' and p=='Late' and key!='Clean':
                            assert ci[1]>0
                            count+=1
    print(c,n,'passed')
assert count==56
print(count,'registered lower limits positive')
