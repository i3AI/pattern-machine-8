"""Post-hoc estimates. No changed observation enters learning."""
import json
import numpy as np
from run import BASE,SEEDS,CASES,F,R,load


def inspect(a):
    errors=(a['pred'][F+1,2,[0,5],0].astype(float)-a['y'][F+1,0])**2
    t=slice(R-1024,R)
    x=a['x'][t]
    src=x[:,8:]
    v=(x*a['v']).sum(-1)
    delta=-2*a['z'][t]*v[:,0,None]
    effects=[]
    for j in (8,9,10):
        state=a['state'][j]
        w=state[24:72].reshape(12,2,2)
        base=state[:24].reshape(12,2)
        h=np.einsum('ijk,tik->tij',w[8:],src)
        forecast=x[:,0]@w[0].T
        gram=h.transpose(0,2,1)@h+.25*np.eye(2)
        err=a['y'][t,8:]-(src*base[8:]).sum(-1)
        def predict(r):
            rhs=h.transpose(0,2,1)@r[...,None]
            code=np.linalg.solve(gram,rhs)[:,:,0].clip(-2,2)
            return (code*forecast).sum(1)
        before=predict(err)
        effects.append([float(np.linalg.norm(predict(err-2*v[:,8:]*a['z'][t,c,None]*(a['labels'][t,8:]==c))-before)
                              /np.linalg.norm(delta[:,c])) for c in (0,1)])
    return dict(next=errors.tolist(),effect=effects)


if __name__=='__main__':
    out={}
    for case in CASES:
        rows=[inspect(load(s,case)) for s in SEEDS]
        err,base=np.array([r['next'] for r in rows]).T
        effect=np.mean([r['effect'] for r in rows],axis=0)
        out[case]=dict(rows=rows,effect=effect.tolist(),mse=err.mean(),local=base.mean(),
              median=np.median(1-err/base),pooled=1-err.sum()/base.sum(),smallest=base.min(),wins=int((err<base).sum()))
        print(case,{k:v for k,v in out[case].items() if k!='rows'})
    (BASE/'diagnostic.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
