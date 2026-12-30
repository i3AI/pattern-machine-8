import json
from run import *

PHASES={'early':(0,80),'linked':(80,160),'break':(160,176),'independent':(160,256),'offLate':(208,256),
        'return':(256,272),'restored':(256,384),'late':(304,384),'life':(0,384),'sinceCopy':(160,384)}
PAIRS=[('Effect',k) for k in ['Fast','Across','Local','Broken','Scalar','Matrix','Raw','Home']]+[
    ('Joint','Home'),('Scalar','Fast'),('Scalar','Broken'),('Matrix','Fast'),('Matrix','Broken'),('Old','Fast'),('Old','Effect')]
BOOT=np.random.default_rng(849).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.percentile(CNT@x/20,[2.5,97.5])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def per_case(stats):
    a,b,c,d=stats.transpose(4,0,1,2,3)
    totals=(b+d).sum(2)
    offsets=((a+c)**2/57).sum(2)
    parts={'centered':totals-offsets,'total':totals,'offset':offsets,'first':b.sum(2),'rest':d.sum(2)}
    result={}
    for key,(lo,hi) in PHASES.items():
        out=result[key]={}
        for name,x in parts.items():
            y=x[:,lo:hi].sum(1)
            base=(totals[:,lo:hi].sum(1) if name=='offset' else y)[:,:1]
            v=(y[:,:1]-y)/base
            methods=METHODS if lo>=160 else METHODS[:-1]
            diff={p+'-'+q:desc(v[:,methods.index(p)]-v[:,methods.index(q)]) for p,q in PAIRS if p in methods}
            out[name]=dict(values=v[:,:len(methods)].tolist(),summary={k:desc(v[:,i]) for i,k in enumerate(methods)},diff=diff)
    for metric in ('centered','total'):
        y=parts[metric].reshape(20,24,16,len(METHODS)).sum(2)
        result[metric+'Curve']=(1-y/y[:,:,:1]).mean(0).T.tolist()
    return result


if __name__=='__main__':
    vals=np.stack([load(s)['sums'] for s in SEEDS])
    result={}
    for j,c in enumerate(CASES):
        v=result[c]=per_case(vals[:,:,j*N:(j+1)*N])
        print(c,METHODS)
        for k in PHASES:
            print(k,np.round([100*z[0] for z in v[k]['total']['summary'].values()],2))
        for k in ['linked','late']:
            print(k,'centered',np.round([100*z[0] for z in v[k]['centered']['summary'].values()],2))
            for p,z in v[k]['total']['diff'].items():
                print(p,np.round(100*np.array(z[:3]),3),z[3])
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
