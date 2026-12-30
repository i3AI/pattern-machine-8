"""Post hoc simplification and sensitivity to timing of the first returning outcome."""
import json
import numpy as np
from score import load,windows,BASE,SEEDS,WORLDS


def measure(a):
    d=a['down'][:,0]
    x=a['x']
    step=np.diff(x,axis=0)
    gain=np.zeros(len(step))
    for t in range(128,len(step),128):
        k=slice(max(0,t-1024),t)
        gain[t:t+128]=(step[k]*d[k]).sum()/((d[k]**2).sum()+.001*d[k].size)
    p=np.stack((a['pred'][:,0],x[:-1]+d*gain[:,None],x[:-1]+d),axis=1)
    def savings(t,delta=0):
        y=x[t+1]
        return 1-((p[t+delta]-y[:,None])**2).sum((0,2))/((x[t+delta]-y)**2).sum()
    indices=windows(a)
    return np.array([savings(t) for t in indices]+[savings(indices[4],-1)])


def summarize(world):
    x=np.stack([measure(load(s,world)) for s in SEEDS])
    diff=x[:,:,0]-x[:,:,1]
    idx=np.random.default_rng(825).integers(20,size=(20000,20))
    return dict(mean=x.mean(0).tolist(),seeds=x.tolist(),change=diff.mean(0).tolist(),
                interval=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist())


if __name__=='__main__':
    results={d:summarize(d) for d in WORLDS}
    for d,r in results.items():
        print(d,np.round(np.c_[r['mean'],r['change'],r['interval']],5))
    (BASE/'diagnostic.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
