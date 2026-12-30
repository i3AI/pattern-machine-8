import json
from run import *

PHASES={'early':(0,64),'developing':(64,128),'middle':(128,256),'late':(256,384),'life':(0,384),'sinceCopy':(128,384)}
PAIRS=[('Across',k) for k in ['Fast','Mean','Broken','Raw','One','Self','Home']]+[('Joint','Home'),('Old','Fast'),('Old','Broken'),('Driver','Fast')]
BOOT=np.random.default_rng(848).integers(20,size=(20000,20))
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
            if name=='centered':v[:,1]=0
            methods=METHODS if lo>=128 else METHODS[:-1]
            diff={p+'-'+q:desc(v[:,methods.index(p)]-v[:,methods.index(q)]) for p,q in PAIRS if p in methods}
            out[name]=dict(values=v[:,:len(methods)].tolist(),summary={k:desc(v[:,i]) for i,k in enumerate(methods)},diff=diff)
    def gap(key):return np.diff(np.array(result[key]['centered']['values'])[:,[6,5]],axis=1)[:,0]
    result['change']=desc(gap('late')-gap('developing'))
    y=parts['centered'].reshape(20,24,16,len(METHODS)).sum(2)
    result['curve']=(1-y/y[:,:,:1]).mean(0).T.tolist()
    return result


if __name__=='__main__':
    vals=np.stack([load(s)['sums'] for s in SEEDS])
    result={}
    for j,c in enumerate(CASES):
        v=result[c]=per_case(vals[:,:,j*N:(j+1)*N])
        print(c)
        for k,z in v['late']['centered']['summary'].items():
            print(k,np.round(100*np.array(z[:3]),3),z[3],np.round([100*v['late'][p]['summary'][k][0] for p in ['total','offset','first','rest']],3))
        for k,z in v['late']['centered']['diff'].items():
            print(k,np.round(100*np.array(z[:3]),3),z[3])
        print('change',v['change'])
        print('Across over time',[v[k]['centered']['summary']['Across'][0] for k in PHASES])
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
