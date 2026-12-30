import json
import numpy as np
from run import B,N,CASES,SEEDS,BASE,load


def decompose(a):
    t=np.arange(N)
    g=(a['schedule']>=2).astype(int)
    p=a['pred'][t,g].astype(float)
    y=a['y'].reshape(N,3,4)[t,g*2]
    r=y-p[:,7]
    delta=p[:,:2]-p[:,7,None]
    out={}
    for k,sl in [('All',slice(N)),('Change',slice(B,B+128)),('Reversal',slice(3*B,3*B+128))]:
        den=(r[sl]**2).sum()
        align=2*(delta[sl]*r[sl,None]).sum((0,2))/den
        energy=(delta[sl]**2).sum((0,2))/den
        np.testing.assert_allclose(align-energy,1-((p[sl,:2]-y[sl,None])**2).sum((0,2))/den)
        out[k]=np.stack([align,energy],axis=1).tolist()
    first=np.flatnonzero((g==0)&(t>=2*B))[0]
    assert np.array_equal(p[first,0],p[first,6])
    return dict(out,first=int(first),errors=((p[first,[0,7]]-y[first])**2).mean(1).tolist())


if __name__=='__main__':
    result={}
    for case in CASES:
        rows=[decompose(load(s,case)) for s in SEEDS]
        err,base=np.array([a['errors'] for a in rows]).T
        out={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in ['All','Change','Reversal']}
        out.update(wins=int((err<base).sum()),immediate=sum(r['first']==2*B for r in rows),
                   pooled=1-err.sum()/base.sum(),last=max(r['first'] for r in rows))
        print(case,out)
        result[case]=dict(out,rows=rows)
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
