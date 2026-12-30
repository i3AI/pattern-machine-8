import json
from run import *

PHASES=dict(start=(0,16),practiced=(112,160),onset=(160,176),gap=(208,256),back=(256,272),
            late=(304,384),post=(256,384),life=(0,384),anchor=(0,384),anchorPost=(256,384))
PAIRS=[(a,b) for a in BANK for b in ['Fast','Pool','Private','Random']]+[
    (p,k) for p in PROBES for k in ['Fast','Pool']]+[
    ('Support','Live'),('Support','Frozen'),('Live','Frozen'),('Pool','Plain'),('Pool','Fast'),
    ('Private','Fast'),('Random','Fast'),('ProbeSupport','ProbeLive'),('ProbeLive','ProbeFrozen'),
    ('ProbeSupport','ProbeFrozen')]+[('Probe'+k,k) for k in BANK]
BOOT=np.random.default_rng(851).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.percentile(CNT@x/20,[2.5,97.5])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def per_case(stats,choices):
    a,b,c,d=stats.transpose(4,0,1,2,3)
    totals=b+d
    offsets=(a+c)**2/57
    parts={'centered':totals-offsets,'total':totals,'offset':offsets,'first':b,'rest':d}
    result={}
    for key,(lo,hi) in PHASES.items():
        ring=slice(None,12) if key.startswith('anchor') else slice(12,None)
        methods=METHODS if lo>=256 else METHODS[:-3]
        out=result[key]={}
        for name,x in parts.items():
            y=x[:,lo:hi,ring,:len(methods)].sum((1,2))
            base=(totals[:,lo:hi,ring,:1].sum((1,2)) if name=='offset' else y[:,:1])
            v=(y[:,:1]-y)/base
            diff={p+'-'+q:desc(v[:,methods.index(p)]-v[:,methods.index(q)]) for p,q in PAIRS if p in methods and q in methods}
            out[name]=dict(values=v.tolist(),summary={k:desc(v[:,i]) for i,k in enumerate(methods)},diff=diff)
    y=totals[:,:,12:,:-3].reshape(20,24,16,12,len(METHODS)-3).sum((2,3))
    result['curve']=(1-y/y[:,:,:1]).mean(0).T.tolist()
    target=choices[:,128:160,12:,1:4].mean((1,2))>.5
    usage=choices[:,:,:,1:4]==target[:,None,None]
    result['use']=usage.mean((0,2)).T.tolist()
    result['B']=usage[:,:,12:].mean((0,2)).T.tolist()
    return result

if __name__=='__main__':
    def read(s):
        with np.load(name(s)) as z:return z['sums'],z['choice']
    values,choice=map(np.stack,zip(*(read(s) for s in SEEDS)))
    result={}
    for i,path in enumerate(PATHS):
        result[path]={}
        for j,c in enumerate(CASES):
            v=result[path][c]=per_case(values[:,:,i,j],choice[:,:,i,j])
            print(path,c,METHODS)
            for k in PHASES:
                print(k,np.round([100*z[0] for z in v[k]['total']['summary'].values()],2))
            for k in (['back'] if i==0 else ['late']):
                for p,z in v[k]['total']['diff'].items():
                    print(p,np.round(100*np.array(z[:3]),3),z[3])
    (BASE/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
