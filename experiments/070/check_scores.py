from verify import *
import json
idx=np.random.default_rng(870).choice(16,(20000,16))
weights=np.stack([(idx==v).mean(1) for v in range(16)],1)
def confirm(x,row):
    q=np.quantile(weights@x,[.025,.975])
    check([x.mean(),*q,sum(x>0),np.median(x),min(x),87000+x.argmin()],row)
tab=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'extra.json').read_text())
for p,c in JOBS:
    k=c+str(p);q=tab[k]
    records=[load(s,p,c) for s in SEEDS]
    loss=np.stack([a['loss'] for a in records]);fork=np.stack([a['fork'] for a in records])
    assert len(q)==68
    for name,arms in [('Both',[0,1]),('Drift',[0]),('Ring',[1])]:
        for key,lo,hi in [('Handoff',0,8),('First',0,1),('Later',8,32),('Solo',0,32),('Return',0,32),('Late',0,32),('Active',0,32)]:
            if key in ['Return','Late']:indices=[(body,tick) for body in arms for tick in range(2304 if key=='Late' else 2048,2560)]
            else:
                start=1 if key in ['Handoff','First'] else 0
                indices=[(block%2,32*block+i) for block in range(start,64) if block%2 in arms for i in range(lo,hi)]
            if key=='Active':indices+=[(body,tick) for body in arms for tick in range(2048,2560)]
            bodies,ticks=np.array(indices).T
            x=loss[:,bodies,ticks].mean(1)
            for j,met in enumerate(['Cost','Error']):
                rec=q[name+key+met]
                check(x[:,:,j],rec['raw'])
                values=dict(zip(NAMES,x[:,:,j].T))
                for m,v in rec['stats'].items():confirm(values[m],v)
                for pair,v in rec['diff'].items():
                    l,r=pair.split('-');confirm(values[l]-values[r],v)
            rec=q[name+key+'Fork'];assert rec['count']==len(indices)
            alt=fork[:,bodies,ticks].mean(1);check(alt,rec['raw']);confirm(np.zeros(16) if key in ['Later','Late'] or (key=='Return' and name=='Ring') else alt-x[:,0,0],rec['stats'])
            if name=='Both' and key=='Handoff':
                check(loss[:,bodies,ticks].reshape(16,63,8,10,2).mean((0,1)),q['curve'])
    check(q['links'],[r['r'][1] for r in records])
    check(q['noise'],[r['var'] for r in records])
    check(q['width'],[np.linalg.matrix_rank(r['basis']) for r in records])
    cost=np.array(q['BothHandoffCost']['raw'])
    confirm(1.02*cost[:,1]-cost[:,0],q['tolerance'])
    traces=[]
    for j,s in enumerate(SEEDS):
        with np.load(BASE/'diagnostic'/path(s,p,c).name) as a:
            t=a['trace']
        traces.append(t)
        for block,x in enumerate(t,1):
            arm=block%2;start=32*block
            check(x[:,0,4],loss[j,arm,start:start+8,0,0])
            check(x[:,0,0],records[j]['context'][arm,start:start+8,0])
            check(x[0,2:,0],[.9,-.9]);check(x[1:,:,0],.9*x[:-1,:,3])
        check(t[0,0,1,0],records[j]['context'][1,32,2])
    check(np.array(traces).reshape(-1,8,4,5).mean(0),extra[k]['profile'])
    for key,selection,index in [('First',[0],4),('Rest',list(range(1,8)),4),('Total',list(range(8)),4),('Effort',[0],1),('Contrast',[0],2)]:
        y=np.stack([v[:,selection,:,index].reshape(-1,4).mean(0) for v in traces])
        val=dict(Revised=y[:,0],Forced=y[:,1],Coin=(y[:,2]+y[:,3])*.5)
        for name,row in extra[k][key].items():
            v=val[name.split('-')[0]].copy()
            if '-' in name:v-=val['Revised']
            check(v,row['raw']);confirm(v,row['stats'])
    print(k,'statistics checked',flush=True)
