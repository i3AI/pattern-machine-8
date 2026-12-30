import json
import numpy as np
from run import N,BASE,SEEDS,CASES,ORDERS,load,input_rows
from score import U


def separate(a,k,y):
    p=a['pred'][k].astype(float).transpose(0,2,1,3).reshape(N,-1,8)
    residual=p-y[:,None,[0,1,2,3,8,9,10,11]]
    col=a['end']-4*(a['end']>=8)
    use=(np.arange(8)!=col[:,None])&(np.arange(8)//4==col[:,None]//4)
    assert (use.sum(1)==3).all()
    e=np.where(use[:,None],residual,0.).reshape(16,1024,-1,8)
    count=use.reshape(16,1024,8).sum(1)
    ss=(e*e).sum((1,3))
    bias=((e.sum(1)**2)/np.maximum(count[:,None],1)).sum(2)
    base=ss[:,3].sum()
    total=(ss[:,3,None]-ss)/base
    offset=(bias[:,3,None]-bias)/base
    return np.stack([total,offset,total-offset],axis=-1)


def summarize(a):
    return dict(bins=a.mean(0).tolist(),whole=a.sum(1).mean(0).tolist(),
       changes=a[:,[4,12]].sum(1).mean(0).tolist(),
       other=a[:,[j for j in range(16) if j not in [4,12]]].sum(1).mean(0).tolist())


if __name__=='__main__':
    results={}
    summary=json.loads((BASE/'summary.json').read_text())
    for c in CASES:
        rows=[]
        for seed in SEEDS:
            a=load(seed,c)
            rows.append([separate(a,k,y) for k,y in enumerate(input_rows([a]))])
        results[c]={}
        for k,o in enumerate(ORDERS):
            z=np.array(rows)[:,k]
            np.testing.assert_allclose(z.sum(1)[:,:,0],[v[U]['saved'] for v in summary[c]['rows'][o]],atol=1e-10)
            results[c][o]=r=summarize(z)
            print(c,o,'Total, mean, fluctuation in points')
            for j in [0,1,6,7,8]:
                print(j,*[np.round(100*np.asarray(r[w][j]),2) for w in ['whole','changes','other']])
            print('Prior bins',np.round(100*z[:,:,0,0].mean(0),2))
    (BASE/'diagnostic.json').write_text(json.dumps(results,allow_nan=False)+'\n')
