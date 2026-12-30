from run import *
import json
weights=np.eye(12)[np.random.default_rng(876).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def windows(r):
    t=np.arange(N);mid=(t>=512)&(t<1024)
    return dict(Life=t>=0,Start=t<512,Change=mid,Return=t>=1024,EarlyChange=mid&(t<640),EarlyReturn=(t>=1024)&(t<1152),
                Useful=mid&r['useful'],Independent=mid&~r['useful'])
def overlaps(r):
    l,h=r['truth'].T[:,:,None,None]
    left=r['left'];right=r['right']
    z=np.maximum(0,np.minimum(h,right)-np.maximum(l,left))/(np.maximum(h,right)-np.minimum(l,left))
    w=r['win']
    return z.max(-1),np.take_along_axis(z,w[...,None],axis=2)[...,0]*(w>=0)
def row(s,n,d):
    r=read(s,n,d)
    regret=r['pay'].max(1)[:,None]-r['reward']
    best,got=overlaps(r)
    raw={}
    for key,m in windows(r).items():
        i=m&r['useful']
        raw[key]=dict(count=int(m.sum()),useful=int(i.sum()),regret=regret[m].mean(0),reward=r['reward'][m].mean(0),
            mse=((r['pred'][m]-r['reward'][m])**2).mean(0),work=r['work'][m].mean(),energy=r['energy'][m].mean(),
            candidates=r['count'][m].mean(0),best=best[i].mean(0) if i.any() else [],got=got[i].mean(0) if i.any() else [])
    return raw
def summarize(n,d):
    rows=[row(s,n,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={k:np.array([z[name][k] for z in rows]) for k in rows[0][name]}
        tab=dict(raw={k:v.tolist() for k,v in raw.items()},means={k:v.mean(0).tolist() for k,v in raw.items()})
        x=raw['regret'];size=8 if name in ('Start','Life') else 9
        tab['pairs']={NAMES[i]+NAMES[j]:stat(x[:,j]-x[:,i]) for i,j in [(0,j) for j in range(1,size)]+[(j,7) for j in range(1,size) if j!=7]}
        tab['stats']={NAMES[j]:stat(x[:,j]) for j in range(size)}
        out[name]=tab
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    z={}
    for n in SIZES:
        for d,key in enumerate(DOM):z[key+str(n)]=summarize(n,d)
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
