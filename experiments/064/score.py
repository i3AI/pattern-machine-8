from run import *
import json
WIN=dict(Life=(0,D),First=(0,512),Initial=(S-2048,S),Shift=(S,S+512),Middle=(2*S-2048,2*S),Back=(2*S,2*S+512),Return=(D-2048,D))
MODELS=['Stack','Chain','Brief','Old']
draw=np.eye(16)[np.random.default_rng(864).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(draw@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def score(k,n):
    rows=[load(s,k,n) for s in SEEDS]
    for s,r in zip(SEEDS,rows):
        assert (r['seed'],r['k'],r['n'])==(s,k,n) and all(np.isfinite(v).all() for v in r.values())
        assert np.array_equal(r['pred'][:S,7],r['pred'][:S,0])
    err=np.stack([((a['pred']-a['y'][:,None])**2).mean(2) for a in rows])
    out={'curve':err.mean(0).reshape(-1,512,len(NAMES)).mean(1).T.tolist()}
    times=np.arange(D)
    for key in [*WIN,'Delayed','Hold']:
        def sel(a):
            if key=='Delayed':return a['s']&~a['f']
            if key=='Hold':return ~a['s']
            l,h=WIN[key];return (times>=l)&(times<h)
        masks=[sel(a) for a in rows]
        vals=np.stack([e[i].mean(0) for e,i in zip(err,masks)])
        raw=dict(zip(NAMES,vals.T))
        d={m+'-'+j:stat(x-raw[j]) for m,x in raw.items() for j in MODELS if m!=j}
        q=out[key]=dict(mean=dict(zip(NAMES,vals.mean(0))),raw=vals.tolist(),diff=d,
                        saving={m:stat(1-x/raw['Zero']) for m,x in raw.items()},count=[int(i.sum()) for i in masks])
        if key in WIN:
            q['gates']={}
            for level,b in [('f',0),('s',5)]:
                on,off=[np.stack([a['g'][i&(a[level]==z),b:b+5].astype(float).mean(0) for a,i in zip(rows,masks)]) for z in (True,False)]
                q['gates'][level]={m:dict(on=on[:,j].mean(),off=off[:,j].mean(),gap=stat(on[:,j]-off[:,j])) for j,m in enumerate(NAMES[:5])}
    return out
def decisions(z):
    for m in ['Stack','Chain']:
        print(m,'misses',[(p,t) for p,alts in [('Life',['Parallel','One','Fixed','Linear','Repeat','Zero']),('Middle',['Repeat','Zero']),('Return',['Repeat','Zero'])] for t in alts if z[p]['diff'][t+'-'+m][1]<=0])
        print('gate lower limits',*[round(z[p]['gates'][l][m]['gap'][1],4) for p in ['Middle','Return'] for l in ['f','s']])
    for p,m in [('Life','Brief-Stack'),('Life','Chain-Stack'),('Delayed','Cut-Stack'),('Return','Repeat-Old'),('Return','Zero-Old')]:
        print(p,m,np.round(z[p]['diff'][m][:4],5))
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    data={}
    for n in WIDTHS:
        for k,c in enumerate(DOM):
            print(c,n,*NAMES)
            z=data[c+str(n)]=score(k,n)
            for p in ['Life','Initial','Middle','Return','Delayed','Hold']:
                print(p,*np.round(list(z[p]['mean'].values()),4))
            decisions(z)
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
