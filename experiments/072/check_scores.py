from verify import *
from diagnose import read
import json
idx=np.random.default_rng(872).choice(16,(20000,16))
weights=np.stack([(idx==v).mean(1) for v in range(16)],1)
def confirm(x,row):
    q=np.quantile(weights@x,[.025,.975])
    check([x.mean(),*q,sum(x>0),np.median(x),min(x),87200+x.argmin()],row)
tab=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'extra.json').read_text())
for p,c in JOBS:
    k=c+str(p);q=tab[k];z=extra[k]
    curves=[];keys=set()
    for i,s in enumerate(SEEDS):
        r=load(s,p,c);alt=read(s,p,c)
        lim=r['limits'];periods=[np.arange(l,h) for l,h in zip(lim[:-1],lim[1:])]
        cuts=dict(Lifetime=np.arange(N),Before=np.arange(T),Singles=np.concatenate(periods[1:6]))
        for group,b in dict(Joint=[7,8,9,10],X=[11],D=[12],A=[13]).items():
            for name,j in [('',slice(None)),('Start',slice(0,32)),('Early',slice(0,128)),('Late',slice(-128,None))]:
                cuts[group+name]=np.hstack([periods[l][j] for l in b])
        for name,t in cuts.items():
            x=r['loss'][t].mean(0)
            for a,label in enumerate(('Cost','MSE','Energy')):
                check(x[:,a],q[name+label]['raw'][i]);keys.add(name+label)
                if a<2:
                    y=alt[t,:,a].mean(0)
                    check(y[0]-x[0,a],z[name+label+'Compose']['raw'][i])
                    check(x[2,a]-y[1],z[name+label+'Whole']['raw'][i])
        check(np.linalg.matrix_rank(r['P']),q['width'][i])
        check([[np.count_nonzero(col>=0) for col in r['admitted'][:l].T] for l in (84,168)],q['admissions'][i])
        check([np.linalg.norm(w,ord=1,axis=-1).reshape(-1,3).mean(0) for w in r['probe_weights']],q['mass'][i])
        curves.append(r['probe_loss'])
        for b,title in enumerate(['JointTest','OtherTest']):
            for suffix,j in [('',slice(None)),('First',slice(0,1)),('Next',slice(1,8)),('Late',slice(8,32))]:
                values=r['probe_loss'][b,:,j].reshape(-1,L,3).mean(0)
                for a,label in enumerate(('Cost','MSE','Energy')):
                    name=title+suffix+label
                    check(values[:,a],q[name]['raw'][i]);keys.add(name)
    check(np.mean(curves,axis=(0,2)),q['curve'])
    assert len(keys)==81 and len(q)==89 and len(z)==76
    for name in keys:
        row=q[name];y=np.array(row['raw']);names=PROBES if 'Test' in name else NAMES
        for j,m in enumerate(names):
            confirm(y[:,j],row['stats'][m])
            if j:confirm(y[:,j]-y[:,0],row['diff'][m+'-Compose'])
    for row in z.values():confirm(np.array(row['raw']),row['stats'])
    y=np.array(q['ALateCost']['raw']);confirm(1.05*y[:,5]-y[:,0],q['Tolerance'])
    x=np.array(q['JointTestCost']['raw']);o=np.array(q['OtherTestCost']['raw'])
    confirm((x[:,2]-x[:,0])-(o[:,2]-o[:,0]),q['Specific'])
    for j in [4,5]:confirm(x[:,6]-x[:,j],q['Idle-'+PROBES[j]])
    print(k,'checked',flush=True)
