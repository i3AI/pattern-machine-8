import json
from run import *

PERIODS=dict(solo=(0,J),lateSolo=(J-256,J),first=(J,J+1),jointRun=(J,R),
             firstBack=(R,R+1),back=(R,D),life=(0,D))
BOOT=np.random.default_rng(854).integers(20,size=(20000,20))
F=np.stack([(BOOT==k).sum(1) for k in range(20)],1)/20


def describe(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    lo,hi=np.percentile(F@x,[2.5,97.5])
    return [float(x.mean()),float(lo),float(hi),int((x>0).sum()),float(np.median(x)),
            float(x.min()),int(SEEDS[x.argmin()])]


def feedback(s,c,n):
    with np.load(BASE/'runs'/f'{s}-{c}-{n}-feedback.npz') as z:return dict(z)


def metrics(s,c,n):
    a=load(s,c,n)
    f=feedback(s,c,n)
    result={}
    def add(k,loss,action):
        result[k]=dict(cost=loss,advantage=loss-loss[0],motors=np.count_nonzero(action,axis=2).mean(0))
    def cost(y,g,m):
        return (((y.astype(float)-g[:,None])**2)*m[:,None]).sum(2)/m.sum(1)[:,None]
    loss=cost(a['mean'],.7*a['goal'],a['mask'])
    for k,(i,j) in PERIODS.items():add(k,loss[i:j].mean(0),a['act'][i:j])
    for k in ['before','after']:
        g=.7*np.repeat([1,-1],n)[:,None]
        add(k,cost(a[k+'_mean'],g,np.tile(np.eye(n),(2,1))).mean(0),a[k+'_act'])
    g=.7*a['probes']
    w=a['W']
    sign=np.sign(w)
    conflict=abs(np.sign(g)@sign)<1
    touches=(conflict.astype(int)@(w!=0).T)>0
    for k,ms in [('joint',np.ones_like(touches)),('conflict',touches),('clear',~touches)]:
        e=(a['joint_mean'].astype(float)-g[:,None])**2
        add(k,(e*ms[:,None]).sum((0,2))/ms.sum(),a['joint_act'])
    covered=(w[np.arange(n)[None,:,None],(a['link'].astype(int)-n).clip(min=0)]!=0)&(a['link']>=n)
    coverage=covered.sum((1,2))/(2*n)
    u,v=f['loss'].sum(0)
    misc=dict(coverage=coverage[J//32],returnCoverage=coverage[R//32],jointCoverage=coverage[J//32:R//32].mean(),
              conflict=touches.mean(),feedback=1-v/u,fast=u/(8*n*D),corrected=v/(8*n*D),explore=a['explore'].mean())
    return result,misc,loss.reshape(-1,128,7).mean(1)


def score(c,n):
    rows,misc,curves=zip(*(metrics(s,c,n) for s in SEEDS))
    out={}
    for k in rows[0]:
        item=out[k]={}
        for z in rows[0][k]:
            values=np.stack([r[k][z] for r in rows])
            item[z]={m:describe(x) for m,x in zip(METHODS,values.T)}
            if z=='cost':item['raw']=values.tolist()
    out['extra']={k:describe(np.array([u[k] for u in misc])) for k in misc[0]}
    out['curve']=np.mean(curves,axis=0).T.tolist()
    return out


if __name__=='__main__':
    data={}
    for c in CASES:
        for n in SIZES:
            d=data[c+str(n)]=score(c,n)
            print(c,n)
            for k in ['before','joint','first','conflict','clear','jointRun','after','firstBack','back']:
                a=d[k]
                print(k,round(a['cost']['Combine'][0],4),*(f"{m} {v[0]:.4f} [{v[1]:.4f},{v[2]:.4f}] {v[3]}" for m,v in list(a['advantage'].items())[1:6]))
            print('extra',[(k,np.round(v[:3],5).tolist()) for k,v in d['extra'].items()])
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
