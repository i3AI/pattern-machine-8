"""Keep paired directions separate. Aggregate measurements within a lifetime first."""
import json
import numpy as np
from run import BASE,DOMAINS,LAWS,SEEDS,BASELINE,METHODS,TEST,path


def load(seed,law,t):
    with np.load(path(seed,law,t)) as a:
        return dict(a)


def expected(a):
    row,col=a['edits'][0].T
    return a['highs'][-1,TEST,row]*a['lows'][-1,TEST-row,col]


def metrics(a,d):
    def val(k):
        return a[d+'_'+k]
    mse=((val('pred')-val('target')[:,None])**2).mean((0,2))
    changes=val('changed')-val('pred')[None]
    observed=(changes*val('step')[None,:,None]).sum(-1)
    truth=np.zeros((3,len(TEST)))
    truth[0]=expected(a)
    error=np.abs(observed-truth[:,:,None]).mean(1)
    low=val('hidden')
    ref=val('truth')
    cos=(low*ref).sum((1,2))/(np.linalg.norm(low,axis=(1,2))*np.linalg.norm(ref))
    return dict(saved=1-mse/mse[BASELINE],mse=mse,error=error,cos=cos,
                abs_cos=np.abs(cos),flips=cos<0,training=a['training'],
                bad=(((val('pred')[:,0]-val('target'))**2).sum(1)>
                      ((val('pred')[:,BASELINE]-val('target'))**2).sum(1)).sum())


def summarize(law,t):
    pairs=[load(s,law,t) for s in SEEDS]
    boot=np.random.default_rng(821).integers(20,size=(20000,20))
    def ci(a):
        return [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]
    result={}
    positive=np.ones(20,bool)
    gates={}
    for d in DOMAINS:
        per=[metrics(a,d) for a in pairs]
        x={k:np.stack([r[k] for r in per]) for k in per[0]}
        m={k:v.mean(0).tolist() for k,v in x.items()}
        s=x['saved']
        positive&=s[:,0]>0
        diffs={name:ci(s[:,0]-s[:,j]) for j,name in enumerate(METHODS) if j}
        passed=dict(saving=m['saved'][0]>=.50,taught=m['saved'][0]>=.70*m['saved'][3],
                    reader=m['saved'][4]>=.30,selected=m['error'][0][0]<.20,
                    unused_lower=m['error'][1][0]<.10,unused_upper=m['error'][2][0]<.10)
        if law!='blend':
            for k in ['broadcast','misrouted']:
                passed[k]=diffs[k][1]>0
        gates.update({d+'_'+k:bool(v) for k,v in passed.items()})
        result[d]=dict(mean=m,diffs=diffs,seeds=s.tolist(),cos=x['cos'][:,0].tolist(),
                       failed=np.array(SEEDS)[s[:,0]<=0].tolist(),
                       fixed_failed=np.array(SEEDS)[s[:,4]<=0].tolist())
    gates['wins']=bool(positive.sum()>=16)
    return dict(results=result,gates=gates,passed=all(gates.values()),wins=int(positive.sum()))


if __name__=='__main__':
    report={law:{t:summarize(law,t) for t in DOMAINS} for law in LAWS}
    for law,table in report.items():
        for t,r in table.items():
            print(law,t,r['passed'],r['wins'],[k for k,v in r['gates'].items() if not v])
            for d,v in r['results'].items():
                m=v['mean']
                print(d,'savings',np.round(m['saved'],3),'error',np.round(np.array(m['error'])[:,0],3),
                      'cos',np.round(m['abs_cos'],3),'sign flips',round(m['flips'][0]*20),
                      'lost',v['failed'])
    (BASE/'summary.json').write_text(json.dumps(dict(methods=METHODS,results=report),indent=2)+'\n')
