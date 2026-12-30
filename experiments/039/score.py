import json
import numpy as np
from run import BASE,N,B,METHODS,SEEDS,CASES,ORDERS,input_rows,load

WINDOWS={'Lifetime':(0,N),'Initial':(B-1024,B),'Change':(B,B+128),'Absent':(2*B-1024,2*B),
    'First tick':(2*B,2*B+1),'First block':(2*B,2*B+4),'Continued':(3*B-1024,3*B),
    'Reversal':(3*B,3*B+128),'Final':(N-1024,N)}
IX=np.random.default_rng(839).integers(20,size=(20000,20))
U='Lifetime Unrevealed'


def ci(v):
    x=np.asarray(v,float)
    if not np.isfinite(x).all():return [None]*3
    return [float(x.mean()),*np.percentile(x[IX].mean(1),[2.5,97.5]).tolist()]


def errors(a,k,y):
    t=np.arange(N)
    loss=(a['pred'][k].astype(float)-y.reshape(N,3,4)[:,[0,2],None])**2
    e=loss[t,a['end']//8]
    mask=a['end'][:,None]%4==np.arange(4)
    return {'A':loss[:,0].mean(-1),'C':loss[:,1].mean(-1),
            'Unrevealed':(e*~mask[:,None]).sum(-1)/3,'Revealed':(e*mask[:,None]).sum(-1)}


def stat(x):
    m=x.mean(0)
    v=(1-m/m[3]).tolist() if m[3]>0 else [None]*len(m)
    return dict(mse=m.tolist(),saved=v,harm=(x>x[:,3,None]).mean(0).tolist())


def measure(a,k,y):
    e=errors(a,k,y)
    out={w+' '+g:stat(z[l:r]) for w,(l,r) in WINDOWS.items() for g,z in e.items()}
    out.update({'Lead '+str(j+1):stat(e['Unrevealed'][j::4]) for j in range(4)})
    return out


def aggregate(rows):
    out={}
    for k in rows[0]:
        m=np.mean([r[k]['mse'] for r in rows],axis=0)
        v=np.array([r[k]['saved'] for r in rows],float)
        out[k]=dict(mse=m.tolist(),ci=[ci(t) for t in v.T],wins=(v>0).sum(0).tolist(),
              pooled=(1-m/m[3]).tolist(),harm=np.mean([r[k]['harm'] for r in rows],axis=0).tolist())
    return out


def decide(rows,scores):
    def val(k=U,j=0,c='Ordered'):return np.array([r[k]['saved'][j] for r in rows[c]],float)
    v=val()
    gaps={f'Prior vs {METHODS[j]}':ci(v-val(U,j)) for j in [1,4,5,6,7,8]}
    sh=val(U,0,'Shuffle')
    gaps['Ordered vs Shuffle']=ci(v-sh)
    a=val('Absent A')
    tests=dict(primary=v.mean()>=.05,Long=(v-val(U,7)).mean()>=-.03,Absent=a.mean()>=.05,
           Return=scores['Ordered']['First tick A']['pooled'][0]>0,Shuffle=sh.mean()>=-.02,
           Order=(v-sh).mean()>=.05)
    for j in [1,4,5,6]:
        key='Prior vs '+METHODS[j]
        tests[key]=gaps[key][1]>0
    for j in range(4):
        key='Lead '+str(j+1)
        tests[key]=val(key).mean()>0
    checks={'Primary':v>0,'Absent':a>0,'First block':val('First block A')>0}
    for g in 'AC':
        z=val('Final '+g,2)
        tests['Old '+g]=z.mean()>=.03
        checks['Old '+g]=z>0
        for w in ['Initial ','Final ']:tests[w+g]=val(w+g).mean()>=.03
    failed={str(s):[k for k,x in checks.items() if not x[i]] for i,s in enumerate(SEEDS)}
    tests['Joint']=sum(not r for r in failed.values())>=16
    revised=val(U,10)
    after={'Revised':revised.mean()>=.10,'Shuffle':(val(U,10,'Shuffle')-val(U,9,'Shuffle')).mean()>=-.02}
    for j in [0,9]:
        k='Revised vs '+METHODS[j]
        gaps[k]=ci(revised-val(U,j))
        after[k]=gaps[k][1]>0 and gaps[k][0]>=.05
    cur={}
    for c in ORDERS:
        z=val(U,9,c)
        cur[c]=z.mean()>=.1 and (z>0).sum()>=16
    def misses(x):return [k for k,t in x.items() if not t]
    return dict(failed=failed,prior=misses(tests),revised=misses(after),current=misses(cur),gaps=gaps)


if __name__=='__main__':
    results={}
    print(METHODS)
    for c in CASES:
        rows={k:[] for k in ORDERS}
        for s in SEEDS:
            a=load(s,c)
            for k,y in enumerate(input_rows([a])):rows[ORDERS[k]].append(measure(a,k,y))
        scores={k:aggregate(v) for k,v in rows.items()}
        d=decide(rows,scores)
        results[c]=dict(rows=rows,scores=scores,decision=d)
        print(c,{k:v for k,v in d.items() if k not in ['failed','gaps']},sum(not v for v in d['failed'].values()))
        for order in ORDERS:
            for k in ([U,'Absent A','First tick A','First block A','Initial A','Final A','Final C','Change Unrevealed','Reversal Unrevealed'] if order=='Ordered' else [U]):
                r=scores[order][k]
                print(order,k,np.round(np.array(r['ci'],float)[:,0]*100,2),r['wins'][0],round(r['pooled'][0]*100,2))
        print('Leads',np.round([100*scores['Ordered']['Lead '+str(i+1)]['ci'][0][0] for i in range(4)],2))
        print('Primary',scores['Ordered'][U]['ci'][0],d['gaps']['Prior vs Direct'])
    (BASE/'summary.json').write_text(json.dumps(results,separators=(',',':'),allow_nan=False)+'\n')
