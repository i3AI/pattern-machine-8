import json
import numpy as np
from run import load,BASE,SEEDS
from score import ci,errors,WINDOWS


def visibility(a,t):
    label=a['labels'][a['ref']]
    hidden=1-label[t]
    lag=np.where(hidden==0,7,13)
    return 2*(label[t-lag]==hidden).astype(int)+(label[t-2*lag]==hidden)


def measure(a):
    t=np.arange(*WINDOWS['Absent'])
    e=errors(a)[4][t]
    code=visibility(a,t)
    out=[]
    for k in range(4):
        z=e[code==k].sum(0)
        out.append(dict(count=int((code==k).sum()),saved=(1-z/z[9]).tolist()))
    return out


if __name__=='__main__':
    rows=[measure(load(s,'Ordered')) for s in SEEDS]
    out=[]
    for k in range(4):
        x=np.array([r[k]['saved'] for r in rows])
        d=dict(count=sum(r[k]['count'] for r in rows),saved=x.mean(0).tolist(),gap=ci(x[:,1]-x[:,0]))
        out.append(d)
        print(k,d['count'],np.round(x[:,:3].mean(0)*100,2),np.round(100*np.array(d['gap']),2))
    assert sum(d['count'] for d in out)==20480
    (BASE/'diagnostic.json').write_text(json.dumps(dict(rows=rows,summary=out),allow_nan=False)+'\n')
