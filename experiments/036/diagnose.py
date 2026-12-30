import numpy as np
import json
from run import BASE,SEEDS,B,N,CASES,load
from score import PERIODS

windows={k:PERIODS[k] for k in ['Lifetime','Absent','Final']}
for k in ['Change','Reversal']:
    a,b=PERIODS[k]
    windows[k]=(a,b)
    for j in range(4):windows[k+' +'+str(j*32)]=(a+32*j,a+32*(j+1))


def diagnose(a):
    i=np.arange(N)
    g=(a['schedule']>=2).astype(int)
    same=a['labels'][4+a['pick'],None]==a['labels'][8*g[:,None]+np.arange(4)]
    assert np.all(same.sum(1)==2)
    y=a['y'].reshape(N,3,4)[i,g*2]
    err=(a['pred'][i,g].astype(float)-y[:,None])**2
    out={}
    for k,(l,r) in windows.items():
        v=[a['weights'][l:r,0].mean()]
        for m in [same,~same]:
            q=(err[l:r]*m[l:r,None]).sum((0,2))
            v.extend(1-q[:2]/q[10])
        out[k]=v
    return out

if __name__=='__main__':
    result={}
    for case in CASES:
        rows=[diagnose(load(s,case)) for s in SEEDS]
        result[case]={k:np.mean([r[k] for r in rows],0).tolist() for k in windows}
        for k,v in result[case].items():print(case,k,np.round(np.array(v)*100,2))
    (BASE/'diagnostic.json').write_text(json.dumps(result,allow_nan=False)+'\n')
