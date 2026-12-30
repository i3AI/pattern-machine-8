import json
from run import *

PHASES=dict(start=(0,1536),practiced=(1536,3072),speedup=(3072,3328),faster=(4608,6144),
            back=(6144,6400),late=(7680,T),life=(0,T),signal=(0,T))
PAIRS=[('Repeat',m) for m in METHODS if m!='Repeat']+[(m,'Fast') for m in METHODS if m not in ['Fast','Repeat']]
BOOT=np.random.default_rng(852).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.percentile(CNT@x/20,[2.5,97.5])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def score(c,n):
    vals=[]
    same=[]
    costs=[]
    for s in SEEDS:
        a=load(s,c,n)
        vals.append([a[k].sum(0) for k in ['obs','clean']])
        counts=a['events'][:,-1]
        costs.append([counts.mean(),counts.min(),counts.max()])
        group=a['order']//4
        row=[]
        for k in ('fastlinks','upper','regular','fixed'):
            links=a[k].astype(int)
            taken=group[links[:,:,:2]]==group[:,None,None]
            length=dict(fastlinks=T,upper=counts,regular=T//8-1,fixed=counts)[k]
            valid=np.maximum(0,np.minimum(32,np.asarray(length).reshape(-1,1)-32*np.arange(links.shape[1])))
            valid=np.broadcast_to(valid,taken.shape[:2]).copy()
            valid[:,:2]=0
            row.append((taken.mean(2)*valid).sum()/valid.sum())
        same.append(row)
    v=np.array(vals)
    result=dict(contacts=[desc(row) for row in np.array(same).T],counts=np.array(costs).tolist())
    for p,(lo,hi) in PHASES.items():
        y=v[:,int(p=='signal'),lo//32:hi//32].sum(1)
        r=1-y/y[:,:1]
        result[p]=dict(values=r.tolist(),summary={k:desc(row) for k,row in zip(METHODS,r.T)},
                       diff={a+'-'+b:desc(r[:,METHODS.index(a)]-r[:,METHODS.index(b)]) for a,b in PAIRS})
    curve=v[:,0].reshape(20,36,8,len(METHODS)).sum(2)
    result['curve']=(1-curve/curve[:,:,:1]).mean(0).T.tolist()
    return result


if __name__=='__main__':
    data={}
    for c in CASES:
        for n in SIZES:
            d=data[c+str(n)]=score(c,n)
            print(c,n,METHODS)
            print('packets',np.mean(d['counts'],0),'contacts',np.array(d['contacts'])[:,0])
            for p in PHASES:print(p,np.round(np.array(list(d[p]['summary'].values()))[:,0]*100,3))
            for k,v in d['life']['diff'].items():print(k,np.round(np.array(v[:3])*100,4),v[3])
    (BASE/'summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
