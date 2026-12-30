import json
from run import *

PHASES={'initial':(1280,G),**{b+p:(G+512*i+j*256,G+512*i+(j+1)*256)
        for i,b in enumerate('BCDE') for j,p in enumerate(['early','late'])},
        'hidden':(G,R),'reveal':(R,R+256),'return':(R+256,D),'life':(0,D)}
PAIRS=[(i,0) for i in range(1,9)]+[(7,1),(4,1)]
BOOT=np.random.default_rng(856).integers(20,size=(20000,20))
F=np.stack([(BOOT==k).sum(1) for k in range(20)],1)/20


def summary(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    lo,hi=np.percentile(F@x,[2.5,97.5])
    return [float(x.mean()),float(lo),float(hi),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def audit(s,c,r):
    with np.load(BASE/'runs'/f'{s}-{c}-{r}-audit.npz') as f:return dict(f)


def metrics(s,c,r):
    a=load(s,c,r)
    b=audit(s,c,r)
    error=(a['out'].astype(float)-.7*a['goal'][:,None])**2
    loss=error.mean(2)
    probe=np.square(a['probeOut'][0].astype(float)-SIGNS[:,None]).mean((0,2))
    d={'probe':dict(cost=probe)}
    for p,(i,j) in PHASES.items():
        fast,final=b['loss'][i:j].mean(0)
        d[p]=dict(cost=loss[i:j].mean(0),forecast=b['mse'][i:j].mean(0),
                  fast=np.array([fast,final,1-final/fast]))
    return d,loss.reshape(-1,128,len(METHODS)).mean(1)


def score(c,r):
    rows,curve=zip(*(metrics(s,c,r) for s in SEEDS))
    result={}
    for p in rows[0]:
        item=result[p]={}
        for key in rows[0][p]:
            mat=np.stack([d[p][key] for d in rows])
            labels=['Fast','Corrected','savings'] if key=='fast' else METHODS
            item[key]={m:summary(col) for m,col in zip(labels,mat.T)}
            if key=='cost':
                item['raw']=mat.tolist()
                item['diff']={METHODS[i]+'-'+METHODS[j]:summary(mat[:,i]-mat[:,j]) for i,j in PAIRS}
    result['curve']=np.mean(curve,0).T.tolist()
    return result


if __name__=='__main__':
    data={}
    for c in CASES:
        for r in REGIMES:
            d=data[c+r]=score(c,r)
            print(c,r)
            for p in ['Clate','Elate','probe']:
                print(p,'cost',np.round([v[0] for v in d[p]['cost'].values()],4))
                for m,v in d[p]['diff'].items():print(m,np.round(v[:3],4),v[3],v[-1])
            for p in ['life','Elate']:print(p,'feedback',d[p]['fast']['savings'])
        interaction=data[c+'Interaction']={}
        for p in ['probe',*PHASES]:
            def gap(r):
                y=np.array(data[c+r][p]['raw'])
                return y[:,7]-y[:,0]
            interaction[p]=summary(gap('Cross')-gap('Same'))
        print('cross',interaction['Elate'])
    (BASE/'summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
