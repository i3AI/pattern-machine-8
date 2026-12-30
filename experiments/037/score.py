import json
import numpy as np
from run import BASE,SEEDS,METHODS,CASES,B,N,load
WINDOWS={'Lifetime':(0,N),'Initial':(B-1024,B),'Change':(B,B+128),'Absent':(2*B-1024,2*B),
         'First tick':(2*B,2*B+1),'First block':(2*B,2*B+4),'Continued':(3*B-1024,3*B),
         'Reversal':(3*B,3*B+128),'Final':(N-1024,N)}
GROUPS=['A','C','Active','Unrevealed','Hidden','Seen','Revealed']
IX=np.random.default_rng(837).integers(20,size=(20000,20))
H='Absent Hidden'
U='Lifetime Unrevealed'


def ci(x):
    x=np.asarray(x)
    return [float(x.mean()),*np.percentile(x[IX].mean(1),[2.5,97.5]).tolist()]


def errors(a):
    y=a['y'].reshape(N,3,4)[:,[0,2]]
    e=(a['pred'].astype(float)-y[:,:,None,:])**2
    t=np.arange(N)
    active=e[t,(a['schedule']>=2).astype(int)]
    shown=(a['end']%4)[:,None]==np.arange(4)
    same=a['labels'][a['ref'],None]==a['labels'][:4]
    assert (same.sum(1)==2).all()
    def sub(x,mask):return (x*mask[:,None]).sum(2)/mask.sum(1)[:,None]
    return [e[:,0].mean(-1),e[:,1].mean(-1),active.mean(-1),sub(active,~shown),
            sub(e[:,0],~same),sub(e[:,0],same),sub(active,shown)]


def measure(a):
    out={}
    for g,m in zip(GROUPS,errors(a)):
        for k,(l,r) in WINDOWS.items():
            v=m[l:r]
            mse=v.mean(0)
            out[k+' '+g]=dict(mse=mse.tolist(),saved=(1-mse/mse[9]).tolist(),
                                harm=(v>v[:,9,None]).mean(0).tolist())
    return out


def aggregate(rows):
    out={}
    for k in rows[0]:
        v={j:np.array([r[k][j] for r in rows]) for j in ['mse','saved','harm']}
        mse=v['mse'].mean(0)
        out[k]=dict(mse=mse.tolist(),ci=[ci(t) for t in v['saved'].T],
              wins=(v['saved']>0).sum(0).tolist(),harm=v['harm'].mean(0).tolist(),pooled=(1-mse/mse[9]).tolist())
    return out


def decide(o,s):
    def val(k,j=0,rows=o):return np.array([r[k]['saved'][j] for r in rows])
    def gap(k,j,l,rows=o):return val(k,j,rows)-val(k,l,rows)
    contrasts={}
    for k in [H,U]:
        for j in range(5):
            for l in [5,8]:
                contrasts[k+' '+METHODS[j]+' vs '+METHODS[l]]=ci(gap(k,j,l))
            if j:contrasts[k+' '+METHODS[j]+' vs Project']=ci(gap(k,j,0))
        contrasts[k+' Recall vs Teach']=ci(gap(k,1,2))
        contrasts[k+' Dense vs Project']=ci(gap(k,10,0))
    def common(j):
        return {'Hidden':val(H,j).mean()>=.10,
                'Return wins':(val('First block A',j)>0).sum()>=16,
                'Unrelated':gap(U,j,5,s).mean()>=-.02,
                **{k+' vs '+METHODS[l]:ci(gap(k,j,l))[1]>0 for k in [H,U] for l in [5,8]}}
    gates=common(0)
    t=np.mean([r['First tick A']['mse'] for r in o],0)
    gates.update({'Blind A':val('Absent A',6).mean()>=.1,'Seen A':val('Absent Seen').mean()>=.25,
                  'A':val('Absent A').mean()>=.2,'Dense':val(H,10).mean()>=.3,
                  'Return pooled':1-t[0]/t[9]>=.1,'Shuffled blind':val(U,6,s).mean()>=-.02})
    checks={'Hidden':val(H)>0,'First block':val('First block A')>0,'Shuffled':gap(U,0,5,s)>=-.05}
    for g in 'AC':
        for k in ['Initial ','Final ']:gates[k+g]=val(k+g).mean()>=.2
        gates['Old '+g]=val('Final '+g,7).mean()>=.15
        checks['Old '+g]=val('Final '+g,7)>0
    failures={str(seed):[k for k,v in checks.items() if not v[i]] for i,seed in enumerate(SEEDS)}
    gates['Joint']=sum(not v for v in failures.values())>=16
    alt={}
    for j in range(1,5):
        a=common(j)
        for k in [H,U]:
            v=ci(gap(k,j,0))
            a[k+' advantage']=v[0]>=.03 and v[1]>0
        alt[METHODS[j]]=[name for name,v in a.items() if not v]
    return dict(gates={k:bool(v) for k,v in gates.items()},failures=failures,contrasts=contrasts,
                alternatives=alt,simple=bool(all(gap(k,3,0).mean()>-.02 for k in [H,U])))


if __name__=='__main__':
    rows={c:[measure(load(s,c)) for s in SEEDS] for c in CASES}
    scores={c:aggregate(rows[c]) for c in CASES}
    decision=decide(*rows.values())
    (BASE/'summary.json').write_text(json.dumps(dict(rows=rows,scores=scores,decision=decision),
                           separators=(',',':'),allow_nan=False)+'\n')
    print({k:v for k,v in decision.items() if k!='contrasts'})
    print(METHODS)
    for c,v in scores.items():
        for k in ([H,U,'Lifetime Revealed','Absent Seen','Absent A','First tick A','First block A',
            'Initial A','Initial C','Change Unrevealed','Reversal Unrevealed','Final A','Final C'] if c=='Ordered' else [U,H]):
            r=v[k]
            print(c,k,np.round(np.array(r['ci'])[:,0]*100,2),r['wins'][0],round(100*r['pooled'][0],2))
