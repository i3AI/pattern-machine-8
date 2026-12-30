import json
import numpy as np
from run import BASE,N,B,SEEDS,CASES,METHODS,P,load,readouts

WINDOWS={'Lifetime':(0,N),'Autonomous':(B,N),'Initial':(B-1024,B),'Change':(B,B+128),
    'Absent':(2*B-1024,2*B),'First tick':(2*B,2*B+1),'First block':(2*B,2*B+4),
    'Late fault':(3*B-1024,3*B),'Reversal':(3*B,3*B+128),'Final':(N-1024,N)}
GROUPS=['Unrevealed','Revealed','Active','Chosen A','Chosen C','Common A','Common C','Blind A','Blind C','Old A','Old C']
IX=np.random.default_rng(838).integers(20,size=(20000,20))
U='Autonomous Unrevealed'


def ci(x):
    v=np.asarray(x)
    return [float(v.mean()),*np.percentile(v[IX].mean(1),[2.5,97.5]).tolist()]


def losses(a):
    z=readouts(a)
    y=a['y'].reshape(N,3,4)[:,[0,2]]
    l=a['local'].astype(float).reshape(N,2,4)
    i=np.arange(N)
    g=a['end']//8
    p=np.concatenate([a['pred'],l[i,g,None]],axis=1)
    err=(p-y[i,g,None])**2
    mask=np.arange(4)==a['end'][:,None]%4
    e=[(err*~mask[:,None]).sum(2)/3,(err*mask[:,None]).sum(2),err.mean(2)]
    for j in range(4):
        for k in range(2):
            p=np.concatenate([z[:,:,j,k],l[:,k,None]],axis=1)
            e.append(((p-y[:,None,k])**2).mean(-1))
    return dict(zip(GROUPS,e))


def measure(a):
    v=losses(a)
    out={}
    for k,(start,end) in WINDOWS.items():
        sl=slice(start,end)
        q=a['pick'][sl]
        share=(q[:,:,None]==np.arange(4)).mean(0)
        out[k]=dict(share=share.tolist(),fault=share[:,int(a['fault'])].tolist(),
             concentration=(share**2).sum(1).tolist(),reward=a['credit'][sl,:,1].mean(0,dtype=float).tolist())
        for g,loss in v.items():
            x=loss[sl]
            m=x.mean(0)
            out[k+' '+g]=dict(mse=m.tolist(),saved=(1-m/m[-1]).tolist(),harm=(x>x[:,[-1]]).mean(0).tolist())
    return out


def aggregate(rows):
    out={}
    for k in rows[0]:
        if k in WINDOWS:
            out[k]={j:np.mean([r[k][j] for r in rows],axis=0).tolist() for j in rows[0][k]}
            continue
        m=np.mean([r[k]['mse'] for r in rows],axis=0)
        x=np.array([r[k]['saved'] for r in rows])
        out[k]=dict(mse=m.tolist(),ci=[ci(v) for v in x.T],pooled=(1-m/m[-1]).tolist(),
                   harm=np.mean([r[k]['harm'] for r in rows],0).tolist(),wins=(x>0).sum(0).tolist())
    return out


def arr(rows,k,j,field='saved'):
    return np.array([r[k][field][j] for r in rows])


def evaluate(rows,steady):
    out={}
    for j,name in enumerate(METHODS):
        def v(k):return arr(rows,k,j)
        def gap(k):return v(k)-arr(rows,k,0)
        d={METHODS[l]:ci(v(U)-arr(rows,U,l)) for l in [0,1]}
        tests={'Random':d['Random'][0]>=.03 and d['Random'][1]>0,'Cycle':d['Cycle'][1]>0,
               'Absent':v('Absent Common A').mean()>=.2,'First tick':steady['First tick Common A']['pooled'][j]>=.1,
               'Blind':v('Absent Blind A').mean()>=.1}
        joint={'Advantage':gap(U)>0,'First block':v('First block Common A')>0}
        for k in ['Change','Reversal']:tests[k]=gap(k+' Unrevealed').mean()>=-.1
        for g in 'AC':
            q=gap('Final Common '+g)
            old=v('Final Old '+g)
            tests['Common '+g]=q.mean()>=-.05
            tests['Old '+g]=old.mean()>=.20
            joint['Common '+g]=q>=-.10
            joint['Old '+g]=old>0
        failed={str(s):[k for k,w in joint.items() if not w[i]] for i,s in enumerate(SEEDS)}
        count=sum(not x for x in failed.values())
        tests['Joint']=count>=16
        out[name]=dict(contrasts=d,miss=[k for k,x in tests.items() if not x],count=count,failed=failed)
    return out


def decide(rows,scores):
    results={c:evaluate(rows[c],scores[c]) for c in CASES}
    avoid={}
    reserve={}
    worse=np.minimum(*[np.array([r[U]['saved'] for r in rows[c]]) for c in CASES])
    for j,name in enumerate(METHODS):
        a,b=[arr(rows[c],'Late fault',j,'fault') for c in CASES]
        avoid[name]=ci(a-b)
    for c in CASES:
        reserve[c]={k:ci(arr(rows[c],k,4,f)-arr(rows[c],k,5,f)) for k,f in
           [(U,'saved'),('Final Common A','saved'),('Final Common C','saved'),
            ('Final Old A','saved'),('Final Old C','saved'),('Autonomous','reward')]}
    elig=[j for j in [2,3,5,4] if all(not results[c][METHODS[j]]['miss'] for c in CASES)]
    winner=None
    alts={}
    if elig:
        chosen=elig[0]
        for j in elig[1:]:
            v=ci(worse[:,j]-worse[:,elig[0]])
            alts[METHODS[j]]=v
            if v[0]>=.03 and v[1]>0 and worse[:,j].mean()>worse[:,chosen].mean():chosen=j
        winner=METHODS[chosen]
    return dict(worlds=results,avoid=avoid,reserve=reserve,winner=winner,alternatives=alts)


if __name__=='__main__':
    rows={c:[measure(load(s,c)) for s in SEEDS] for c in CASES}
    scores={c:aggregate(rows[c]) for c in CASES}
    decision=decide(rows,scores)
    (BASE/'summary.json').write_text(json.dumps(dict(rows=rows,scores=scores,decision=decision),allow_nan=False,separators=(',',':'))+'\n')
    print(METHODS,decision['winner'],decision['alternatives'])
    for c in CASES:
        for k,d in decision['worlds'][c].items():print(c,k,d['count'],d['miss'],np.round(100*np.array(d['contrasts']['Random']),2))
        for k in [U,'Change Unrevealed','Reversal Unrevealed','Absent Blind A','Absent Common A','First tick Common A','Final Common A','Final Common C','Final Old A','Final Old C']:
            print(k,np.round(np.array(scores[c][k]['ci'])[:-1,0]*100,2))
        print('late fault',np.round(scores[c]['Late fault']['fault'],3))
    print(decision['avoid'])
