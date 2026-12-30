import json
import numpy as np
from run import BASE,SEEDS,WORLDS,DST,load,probes

def inspect(a):
    w=a['state'][:,24:48].reshape(13,3,4,2)
    norms=np.linalg.norm(w,axis=-1)
    align=abs((w*a['v'].reshape(3,4,2)).sum(-1))/(.9*norms)
    code=probes(a,'codes')[1][:,4:6,0]
    sign=a['sign'][-4096:,0]
    r2=[np.corrcoef(c,sign)[0,1]**2 for c in code.T]
    error=probes(a)[1][:,6:8].astype(float)-a['y'][-4096:].reshape(-1,3,4)[:,DST[6:8],None,:]
    loss=(error**2).sum(-1)
    return dict(norm=norms.mean(2).tolist(),alignment=align.mean(2).tolist(),
        clip=(abs(w)>=2).mean((2,3)).tolist(),r2=r2,loss=(loss[:,:,0]>loss[:,:,8]).mean(0).tolist())

if __name__=='__main__':
    result={}
    for name in WORLDS:
        rows=[inspect(load(s,name)) for s in SEEDS]
        result[name]=dict(rows=rows)
        for k in rows[0]:
            v=np.mean([r[k] for r in rows],axis=0)
            result[name][k]=v.tolist()
            print(name,k,np.round(v[[4,8,12]] if v.ndim==2 else v,5))
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
