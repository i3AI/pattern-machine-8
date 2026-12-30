import json
import numpy as np
from run import BASE,N,SEEDS,WORLDS,METHODS,DST,TICKS,load,probes

def measure(a):
    y=a['y'].reshape(N,3,4)
    train=a['train'].astype(float)-y[np.arange(N),DST[a['schedule']]][:,None,:]
    p,q=probes(a)
    change=np.r_[False,np.diff(a['sign'][:,0])!=0][-4096:]
    out={}
    def add(name,e):
        mse=np.square(e).mean((0,-1))
        saved=1-mse/mse[:,8,None]
        out[name]=dict(n=len(e),mse=mse.tolist(),saved=saved.tolist(),weak=saved.min(0).tolist())
    add('Training',train[:,None])
    early=p.astype(float)-y[TICKS[:2048],:][:,DST[:6],None,:]
    final=q.astype(float)-y[-4096:][:,DST,None,:]
    add('Before',early[:1024,:2])
    add('Arrival',early[1024:,4:6])
    add('Neighbors',final[:,:4])
    add('All',final[:,4:6])
    add('Switch',final[change,4:6])
    add('Steady',final[~change,4:6])
    add('One',final[:,6:8])
    add('Four',final[:,8:])
    return out


def bounds(a):
    v=np.asarray(a)
    ix=np.random.default_rng(833).integers(20,size=(20000,20))
    return np.array([v.mean(0),*np.percentile(v[ix].mean(1),[2.5,97.5],axis=0)]).T.tolist()


def summary(rows,name):
    result=dict(rows=rows)
    for k in rows[0]:
        raw=[r[k] for r in rows]
        result[k]=dict(n=sum(r['n'] for r in raw),ci=bounds([r['weak'] for r in raw]),
                       **{m:np.mean([r[m] for r in raw],axis=0).tolist() for m in ['mse','saved']})
    def weak(k,m=0):return np.array([r[k]['weak'][m] for r in rows])
    def one(k,d,m=0):return np.array([r[k]['saved'][d][m] for r in rows])
    switch=weak('Switch')
    result['failed']=[s for s,v in zip(SEEDS,switch) if v<=0]
    result['contrasts']=c={METHODS[m]:bounds(switch-weak('Switch',m)) for m in [6,3,2,5]}
    c['Neighbors minus Direct']=bounds(weak('Neighbors')-weak('Neighbors',4))
    c['Old B→A change']=bounds(one('Neighbors',1,1)-one('Before',1))
    c['All minus Four']=bounds(weak('All')-weak('Four'))
    if name=='Common':
        result['gates']=dict(overall=weak('All').mean()>=.4,switch=switch.mean()>=.4,wins=len(result['failed'])<=4,
             **{m:c[m][1]>0 for m in ['Fast','Fixed','Stale','Relay']},
             neighbors=weak('Neighbors').mean()>=.3,competitive=c['Neighbors minus Direct'][0]>=-.05,
             transfer=one('Switch',1,1).mean()>=.3,retention=c['Old B→A change'][0]>=-.05,
             fault=weak('One').mean()>=.2,sensitivity=c['All minus Four'][0]>=.3)
    else:result['gates']=dict(isolation=weak('All').mean()>=-.05)
    result["gates"]={k:bool(v) for k,v in result["gates"].items()}
    return result


if __name__=='__main__':
    results={}
    for name in WORLDS:
        r=summary([measure(load(s,name)) for s in SEEDS],name)
        results[name]=r
        print(name,r['gates'],r['failed'])
        print(' '.join(METHODS))
        for k in r['rows'][0]:
            print(k,r[k]['n'],np.round(np.array(r[k]['ci'])[:,0]*100,2))
        print(r['contrasts'])
        print(np.round(np.array(r['Switch']['saved'])*100,2))
    (BASE/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
