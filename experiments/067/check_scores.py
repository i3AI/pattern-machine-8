from extra import *
import json
z=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'extra.json').read_text())
idx=np.random.default_rng(867).choice(16,(20000,16))
w=np.stack([(idx==v).mean(1) for v in range(16)],axis=1)
def check(x,y):np.testing.assert_allclose(x,y,atol=2e-10,rtol=2e-10)
def confirm(x,a):
    lo,hi=np.quantile(w@x,[.025,.975])
    check([x.mean(),lo,hi,sum(x>0),np.median(x),min(x),86700+x.argmin()],a)
for d,c in JOBS:
    key=c+str(d);tab=z[key]
    assert len(tab)==82
    raw=[load(s,d,c) for s in SEEDS]
    loss=np.stack([np.concatenate((r['loss'],get(s,d,c)['loss']),axis=1) for s,r in zip(SEEDS,raw)])
    check(np.array(tab['curve']).T,[b[:,:,:9].mean((0,1)) for b in np.split(loss,72,axis=1)])
    masks=np.stack([r['mask'].all(1) for r in raw])
    for window,l,h in [('Before',1024,1536),('Rotated',1536,2560),('Switched',2560,3584),('Returned',3584,4608),
                       ('Control',1024,4608),('Late',4096,4608),('Turn',1536,1664),('Change',2560,2688),('Reset',3584,3712)]:
        for label,mask in [('',np.ones_like(masks)),('Gap',~masks),('Clear',masks)]:
            x=np.stack([a[l:h][m[l:h]].mean(0) for a,m in zip(loss,mask)])
            for j,metric in enumerate(METRICS):
                k=window+label+metric
                rec=tab[k]
                check(x[:,:9,j],rec['raw'])
                data=dict(zip(MODELS+['Half','Shift'],x[:,:,j].T))
                if k in extra[key]:check(x[:,9:,j],extra[key][k]['raw'])
                for entry in [rec,extra[key].get(k)]:
                    if not entry:continue
                    for name,v in entry['stats'].items():confirm(data[name],v)
                    for name,v in entry['diff'].items():
                        a,b=name.split('-')
                        confirm(data[a]-data[b],v)
    print(key,'statistics confirmed',flush=True)
