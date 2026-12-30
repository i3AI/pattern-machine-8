import json
from run import *

PHASES=dict(start=(0,256),practiced=(768,1024),swap=(1024,1280),changed=(1792,2048),first64=(2048,2112),
            back=(2048,2304),late=(2816,D),original=(0,1024),middle=(1024,2048),restored=(2048,D),life=(0,D))
FEEDBACK=['Alone','Fast','Corrected']
BOOT=np.random.default_rng(853).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.percentile(CNT@x/20,[2.5,97.5])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def metrics(a):
    losses=(a['outcomes']-a['goal'][:,None,None])**2
    choices=a['choice'].astype(int)
    incurred=np.take_along_axis(losses,choices[:,:,None],2)[:,:,0]
    best=losses.min(2)
    delta=lambda y:y[:,:,1:]-y[:,:,:1]
    contact=np.where(np.arange(P)==1,(a['fastlinks']==8+a['line'][:,None,None]).any(2),
                     (a['slowlinks']==8+a['line'][:,None,None]).any(2))
    contact[:,4:]=False
    contact[:,4]=True
    effect=np.square(delta(a['pred'])-delta(a['outcomes'])).mean(2)
    null=np.square(delta(a['outcomes'])).mean(2)
    out={}
    for k,(b,e) in PHASES.items():
        z=slice(b,e)
        avg=lambda y:y[z].mean(0)
        loss=avg(incurred)
        r=dict(loss=loss,skill=1-loss/loss[5],gap=avg(incurred-best),
               best=avg(np.isclose(incurred,best,atol=1e-12,rtol=0)),
               use=avg(np.abs(A[choices,a['line'][:,None]])>0),
               contact=avg(contact)[:5],effect=avg(effect)[:5],null=avg(null)[:5])
        r['gain']=r['null']-r['effect']
        for label,idx in [('internal',slice(0,1)),('external',slice(1,8))]:
            v=a['cost'][idx,z].sum((0,1))
            r[label]=1-v/v[1]
        out[k]=r
    return out,incurred.reshape(-1,64,P).mean(1)


def score(c):
    rows,curve=zip(*(metrics(load(s,c)) for s in SEEDS))
    out={}
    for k in PHASES:
        obj=out[k]={}
        for field in rows[0][k]:
            vals=np.stack([v[k][field] for v in rows])
            labels=FEEDBACK if field in ['internal','external'] else METHODS
            obj[field]={name:desc(col) for name,col in zip(labels,vals.T)}
            if field=='skill':
                obj['values']=vals.tolist()
                obj['diff']={name:desc(vals[:,0]-col) for name,col in zip(METHODS[1:],vals.T[1:])}
    y=np.stack(curve)
    out['curve']=(1-y/y[:,:,5:6]).mean(0).T.tolist()
    return out


if __name__=='__main__':
    results={c:score(c) for c in CASES}
    (BASE/'summary.json').write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
    for c,d in results.items():
        print(c,METHODS)
        for k in PHASES:
            r=d[k]
            print(k,np.round([v[0]*100 for v in r['skill'].values()],2),'contact,use',np.round([r[u]['Slow'][0] for u in ('contact','use')],3))
        for key in ('skill','diff','effect','gain','internal','external'):
            print(key,[(k,np.round(v[:3],5).tolist(),v[3]) for k,v in d['life'][key].items()])
        print('range',np.array(d['curve'])[[0,1,4]].min(),np.array(d['curve'])[[0,1,4]].max())
