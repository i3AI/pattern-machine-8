from run import *
from numpy.testing import assert_allclose as check
import json

data=json.loads((BASE/'summary.json').read_text())
samples=np.random.default_rng(859).choice(20,size=(20000,20))
def confirm(x,values):
    lo,hi=np.quantile(x[samples].mean(axis=1),[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),85900+np.argmin(x)],values,atol=1e-11)

for d in WIDTHS:
    for c in CASES:
        raw={r:[load(seed,d,c,r) for seed in SEEDS] for r in REGIMES}
        for q,role in enumerate(ROLES):
            for met in ['forecast','cost']:
                item=data[c+str(d)][role+met]
                ref={}
                for r in REGIMES:
                    a=np.stack([v[met][q,:,:9 if met=='forecast' else K] for v in raw[r]])
                    check(np.array(item[r]['curve']).T,[m.mean((0,1)) for m in np.split(a,32,axis=1)])
                    for period,sl in [('Before',slice(1536,G)),('Early',slice(G,2304)),
                                      ('Hidden',slice(G,None)),('Late',slice(3072,None))]:
                        y=a[:,sl].mean(1)
                        s=item[r][period]
                        check(y,s['raw'])
                        check(y.mean(0),[s['mean'][k] for k in NAMES[:y.shape[-1]]])
                        for j in range(1,y.shape[-1]):
                            confirm(y[:,j]-y[:,0],s['diff'][NAMES[j]])
                        if r=='Same':ref[period]=y
                        else:
                            change=y-ref[period]
                            confirm(change[:,6]-change[:,0],item[period])
                limits=item['Change']['Late']['diff']
                print(c,d,role,met,'non-positive lower limits:',[k for k,v in limits.items() if v[1]<=0])
print('Summary matches all raw records')
