import json
from run import *

PHASES=dict(start=(0,16),entry=(96,112),linked=(112,160),change=(160,176),changed=(208,256),
            back=(256,272),late=(304,384),C=(0,384),D=(96,384),life=(0,384))
PAIRS=[(p,k) for p in ('Learned','Pair12') for k in ('Fast','Private','Pool','Random','Plain')]+[
    ('Learned','Fixed'),('Pair12','Learned'),('Pair12','Pair1'),('Pair4','Pair1'),('Pair12','Pair4'),
    ('Told','Pair12'),('Pool','Constant'),('Pool','Fast'),('Private','Fast'),('Told','Fast')]
BOOT=np.random.default_rng(850).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.percentile(CNT@x/20,[2.5,97.5])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def per_case(stats):
    a,b,c,d=stats.transpose(4,0,1,2,3)
    totals=b+d
    offsets=(a+c)**2/57
    parts={'centered':totals-offsets,'total':totals,'offset':offsets,'first':b,'rest':d}
    result={}
    for key,(lo,hi) in PHASES.items():
        mask=(np.arange(T)[:,None]>=96)|(np.arange(24)<12)
        if key in ('C','start'):mask[:,12:]=False
        if key in ('D','entry'):mask[:,:12]=False
        mask[:lo]=False
        mask[hi:]=False
        out=result[key]={}
        for name,x in parts.items():
            y=x[:,mask].sum(1)
            base=(totals[:,mask].sum(1) if name=='offset' else y)[:,:1]
            v=1-y/base if name!='offset' else (y[:,:1]-y)/base
            diff={p+'-'+q:desc(v[:,METHODS.index(p)]-v[:,METHODS.index(q)]) for p,q in PAIRS}
            out[name]=dict(values=v.tolist(),summary={k:desc(v[:,i]) for i,k in enumerate(METHODS)},diff=diff)
    totals[:,:96,12:]=0
    y=totals.reshape(20,24,16,24,len(METHODS)).sum((2,3))
    result['curve']=(1-y/y[:,:,:1]).mean(0).T.tolist()
    return result


if __name__=='__main__':
    def read(s):
        with np.load(name(s)) as z:return z['sums'],z['membership']
    values,assignment=map(np.stack,zip(*(read(s) for s in SEEDS)))
    result={}
    for j,c in enumerate(CASES):
        v=result[c]=per_case(values[:,:,j])
        a=assignment[:,:,j]
        match=(a==np.arange(24)//12).mean(2)
        v['agreement']=np.maximum(match,1-match).mean(0).tolist()
        print(c,METHODS)
        for k in PHASES:
            print(k,np.round([100*z[0] for z in v[k]['total']['summary'].values()],2))
        print('agreement',np.round(np.array(v['agreement']).reshape(6,-1).mean(1),3))
        for k in ['life','entry']:
            print(k,'centered',np.round([100*z[0] for z in v[k]['centered']['summary'].values()],2))
            for p,z in v[k]['total']['diff'].items():
                print(p,np.round(100*np.array(z[:3]),3),z[3])
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
