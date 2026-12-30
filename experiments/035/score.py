import json
import numpy as np
from run import BASE,B,N,SEEDS,CASES,METHODS,load

WINDOWS={'Lifetime':(0,N),'Initial':(B-1024,B),'Law change':(B,B+128),
    'Absent':(2*B-1024,2*B),'First tick':(2*B,2*B+1),'First block':(2*B,2*B+4),
    'Reconnected':(2*B,2*B+128),'Continued':(3*B-1024,3*B),
    'Reversal':(3*B,3*B+128),'Final':(N-1024,N)}
GROUPS=['A','C','Active']


def measure(a):
    target=a['y'].reshape(N,3,4)[:,[0,2]]
    error=((a['pred'].astype(float)-target[:,:,None])**2).mean(-1)
    active=error[np.arange(N),(a['schedule']>=2).astype(int)]
    loss=np.concatenate([error,active[:,None]],axis=1)
    def stats(val):
        mse=val.mean(0)
        return dict(mse=mse.tolist(),saved=(1-mse/mse[:,7,None]).tolist(),
                    harm=(val>val[:,:,7,None]).mean(0).tolist())
    out={k:stats(loss[i:j]) for k,(i,j) in WINDOWS.items()}
    out['lead']={k:[stats(loss[i+h:j:4]) for h in range(4)] for k,(i,j) in WINDOWS.items() if j-i>=128}
    out['trace']=[stats(loss[t:t+128])['saved'] for t in range(0,N,128)]
    return out


def bounds(v):
    ix=np.random.default_rng(835).integers(20,size=(20000,20))
    return np.array([v.mean(0),*np.percentile(v[ix].mean(1),[2.5,97.5],axis=0)]).T.tolist()


def avg(rows):
    out={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in ['mse','harm','saved']}
    m=np.array(out['mse'])
    out['pooled']=(1-m/m[:,7,None]).tolist()
    out['wins']=(np.array([r['saved'] for r in rows])>0).sum(0).tolist()
    return out


def aggregate(rows,case):
    out=dict(rows=rows,trace=np.mean([r['trace'] for r in rows],axis=0).tolist())
    for k in WINDOWS:
        v=avg([r[k] for r in rows])
        v['ci']=[bounds(np.array([r[k]['saved'][g] for r in rows])) for g in range(3)]
        if k in rows[0]['lead']:
            v['lead']=[avg([r['lead'][k][j] for r in rows]) for j in range(4)]
        out[k]=v
    def saved(k,g=0,m=0):return np.array([a[k]['saved'][g][m] for a in rows])
    out['contrasts']=c={}
    for j in [3,4,2,5,1]:
        c['Absent A vs '+METHODS[j]]=bounds(saved('Absent')-saved('Absent',0,j))
    c['Active vs Joint']=bounds(saved('Lifetime',2)-saved('Lifetime',2,1))
    ok=(saved('Absent')>0)&(saved('First block')>0)
    for g in [0,1]:
        ok&=(saved('Final',g,6)>0)&(saved('Final',g,8)>=.8)
    out['failed']=[s for s,b in zip(SEEDS,ok) if not b]
    gate=dict(active=saved('Lifetime',2).mean()>=(.15 if case=='Ordered' else -.05))
    for g in [0,1]:gate['Live '+GROUPS[g]]=saved('Final',g,8).mean()>=.8
    if case=='Ordered':
        gate.update({k:v[1]>0 for k,v in c.items()})
        gate.update(lead=all(v['saved'][0][0]>0 for v in out['Absent']['lead']),
            first_tick=out['First tick']['pooled'][0][0]>=.2,first_block=out['First block']['wins'][0][0]>=16,
            joint_wins=ok.sum()>=16)
        for g in [0,1]:
            for k in ['Absent','Continued','Final']:gate[k+' '+GROUPS[g]]=saved(k,g).mean()>=.30
            gate['Old '+GROUPS[g]]=saved('Final',g,6).mean()>=.20
    out['gates']={k:bool(v) for k,v in gate.items()}
    return out


if __name__=='__main__':
    results={}
    for case in CASES:
        r=aggregate([measure(load(s,case)) for s in SEEDS],case)
        results[case]=r
        print(case,'gates failed',[k for k,t in r['gates'].items() if not t],r['failed'])
        print(METHODS)
        for k in WINDOWS:
            print(k,np.round(100*np.array(r[k]['saved'][0]),1),'C/Act',np.round(np.array(r[k]['saved'])[1:,0]*100,1),'A wins',r[k]['wins'][0][0],'A pooled',round(r[k]['pooled'][0][0]*100,1))
        print(r['contrasts'])
        print('harm',np.round(np.array(r['Lifetime']['harm'][2])*100,1),'lead',np.round([100*v['saved'][0][0] for v in r['Absent']['lead']],1))
    (BASE/'summary.json').write_text(json.dumps(results,allow_nan=False,separators=(',',':'))+'\n')
