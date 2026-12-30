import json
from run import BASE,SEEDS,METHODS,CASES,WINDOW,B,N,load
import numpy as np

NAMES=METHODS+['Best']
GROUPS=['A','C','Active']
PERIODS={'Lifetime':(0,N),'Initial':(B-1024,B),'Change':(B,B+128),'Absent':(2*B-1024,2*B),
         'First tick':(2*B,2*B+1),'First block':(2*B,2*B+4),'Continued':(3*B-1024,3*B),
         'Reversal':(3*B,3*B+128),'Final':(N-1024,N)}
IX=np.random.default_rng(836).integers(20,size=(20000,20))


def ci(x):
    x=np.array(x)
    return [x.mean().item(),*np.percentile(x[IX].mean(1),[2.5,97.5]).tolist()]


def losses(p,y):
    d=p.astype(float)-y[:,None]
    x=np.moveaxis(d[:,1:3]-d[:,10,None],1,2).reshape(-1,2)
    z=d[:,10].reshape(-1)
    w=np.linalg.lstsq(x,-z,rcond=None)[0]
    err=np.column_stack([(d*d).mean(2),((x@w+z).reshape(len(y),-1)**2).mean(1)])
    m=err.mean(0)
    return dict(mse=m.tolist(),saved=(1-m/m[10]).tolist(),harm=(err>err[:,10,None]).mean(0).tolist(),
                coef=w.tolist(),count=len(y))


def masks(a):
    q=a['pick'][WINDOW]+4
    i=np.arange(len(q))
    amp=np.einsum('ij,ij->i',a['x'][WINDOW][i,q],a['v'][q])
    return np.abs(amp)>=.6,a['labels'][q,None]==a['labels'][:4]


def intervention(a):
    clear,same=masks(a)
    p=np.concatenate([a['pred'][WINDOW,0],a['tp']]).astype(float)
    y=np.concatenate([a['y'][WINDOW,:4],a['twin'][:,:4]])
    out={}
    for title,valid in [('All',np.ones_like(clear)),('Clear',clear)]:
        for side,use in [('affected',same),('hidden',~same)]:
            mask=np.tile(use[valid],(2,1))
            take=np.tile(valid,2)
            pred=p[take].transpose(0,2,1)[mask].reshape(-1,2,len(METHODS)).transpose(0,2,1)
            out[title+' '+side]=losses(pred,y[take][mask].reshape(-1,2))
    shift=p[1024:,0]-p[:1024,0]
    dy=y[1024:]-y[:1024]
    out['spill']=float((shift[clear[:,None]&~same]**2).sum()/(dy[clear[:,None]&same]**2).sum())
    out['clear']=int(clear.sum())
    return out


def measure(a):
    y=a['y'].reshape(N,3,4)[:,[0,2]]
    p=a['pred']
    t=np.arange(N)
    act=(a['schedule']>=2).astype(int)
    groups=[(p[:,0],y[:,0]),(p[:,1],y[:,1]),(p[t,act],y[t,act])]
    out={k+' '+g:losses(x[l:r],z[l:r]) for k,(l,r) in PERIODS.items() for g,(x,z) in zip(GROUPS,groups)}
    if str(a['case'])=='Ordered':out.update(intervention(a))
    return out


def vector(rows,k,j):
    return np.array([r[k]['saved'][j] for r in rows])


def aggregate(rows):
    out={}
    for k in rows[0]:
        if k in ('spill','clear'):continue
        v=[row[k] for row in rows]
        a={t:np.array([r[t] for r in v]) for t in ['mse','harm','saved','count']}
        m=(a['mse']*a['count'][:,None]).sum(0)
        out[k]=dict(ci=[ci(x) for x in a['saved'].T],mse=a['mse'].mean(0).tolist(),harm=a['harm'].mean(0).tolist(),
                    pooled=(1-m/m[10]).tolist(),wins=(a['saved']>0).sum(0).tolist(),count=int(a['count'].sum()))
    return out


def decide(o,s):
    def gap(rows,k,j,i=0):return vector(rows,k,i)-vector(rows,k,j)
    def val(k,j=0):return vector(o,k,j)
    a='Absent A'
    t='Lifetime Active'
    h='Clear hidden'
    f='Clear affected'
    gates={'Absent A':val(a).mean()>=.50,'History':val(a,2).mean()>=.30,
           'Clear affected':val(f).mean()>=.70,'vs Current':gap(o,f,1).mean()>=-.05,
           'Clear hidden':val(h).mean()>=.30,'vs History':gap(o,h,2).mean()>=-.05,
           'Spill':np.mean([r['spill'] for r in o])<=.05,'Pairs':min(r['clear'] for r in o)>=100,
           'First tick':aggregate_first(o)>=.2,'Scrambled Center':gap(s,t,1).mean()>=-.02,
           'Scrambled History':vector(s,t,2).mean()>=-.02}
    contrasts={}
    for k,js in [(a,[1,2,4,5,11]),(t,[1,2])]:
        for j in js:
            title=k+' vs '+NAMES[j]
            v=ci(gap(o,k,j))
            contrasts[title]=v
            gates[title]=v[1]>0 and (j!=11 or v[0]>=.03)
    checks={'vs Best':gap(o,a,11)>0,'block':val('First block A')>0,
            'affected':val(f)>0,'hidden':val(h)>0,'shuffled':gap(s,t,1)>=-.05}
    for g in ['A','C']:
        for k in ['Initial ','Final ']:gates[k+g]=val(k+g).mean()>=.3
        gates['Old '+g]=val('Final '+g,8).mean()>=.3
        checks['Old '+g]=val('Final '+g,8)>0
    failed={str(seed):[k for k,v in checks.items() if not v[i]] for i,seed in enumerate(SEEDS)}
    gates['Joint']=sum(not v for v in failed.values())>=16
    for rows,case in zip([o,s],CASES):
        gates['Full '+case]=gap(rows,t,7,6).mean()>=-.03
        contrasts[case+' active vs Fixed']=ci(gap(rows,t,3))
    gain=bool(contrasts['Scrambled active vs Fixed'][1]>0 and contrasts['Ordered active vs Fixed'][0]>=-.03)
    return dict(gates={k:bool(v) for k,v in gates.items()},gain=gain,contrasts=contrasts,
                failed=failed,spill=ci([r['spill'] for r in o]))


def aggregate_first(rows):
    m=np.mean([r['First tick A']['mse'] for r in rows],0)
    return 1-m[0]/m[10]


if __name__=='__main__':
    rows={c:[measure(load(s,c)) for s in SEEDS] for c in CASES}
    scores={c:aggregate(rows[c]) for c in CASES}
    decision=decide(*rows.values())
    (BASE/'summary.json').write_text(json.dumps(dict(rows=rows,scores=scores,decision=decision),
                           separators=(',',':'),allow_nan=False)+'\n')
    print(decision,NAMES)
    for c,v in scores.items():
        for k,r in v.items():
            if k.endswith(' A') or 'Active' in k or 'Clear' in k or 'Final' in k:
                print(c,k,np.round(np.array(r['ci'])[:,0]*100,2),r['wins'][0],round(100*r['pooled'][0],2))
