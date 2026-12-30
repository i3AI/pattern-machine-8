from verify import *
import json
idx=np.random.default_rng(869).choice(16,(20000,16))
weights=np.stack([(idx==v).mean(1) for v in range(16)],1)
def confirm(x,row):
    q=np.quantile(weights@x,[.025,.975])
    check([x.mean(),*q,sum(x>0),np.median(x),min(x),86900+x.argmin()],row)
tab=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'extra.json').read_text())
for p,c in JOBS:
    k=c+str(p);q=tab[k]
    records=[load(s,p,c) for s in SEEDS]
    loss=np.stack([a['loss'] for a in records]);fork=np.stack([a['fork'] for a in records])
    assert len(q)==48
    for name,arms in [('Both',[0,1]),('Drift',[0]),('Ring',[1])]:
        for key,lo,hi in [('Handoff',0,8),('First',0,1),('Later',8,32),('Solo',0,32),('Return',0,32)]:
            if key=='Return':indices=[(body,tick) for body in arms for tick in range(2048,2560)]
            else:
                start=1 if key in ['Handoff','First'] else 0
                indices=[(block%2,32*block+i) for block in range(start,64) if block%2 in arms for i in range(lo,hi)]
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
            alt=fork[:,bodies,ticks].mean(1);check(alt,rec['raw']);confirm(np.zeros(16) if key=='Later' or (key=='Return' and name=='Ring') else alt-x[:,0,0],rec['stats'])
            if name=='Both' and key=='Handoff':
                check(loss[:,bodies,ticks].reshape(16,63,8,7,2).mean((0,1)),q['curve'])
    raw={}
    for j,s in enumerate(SEEDS):
        r=records[j]
        with np.load(diagnostic_file(s,p,c)) as a:
            for i,label in enumerate(['Drift','Ring']):
                signs=draw(s,p,0 if c=='Shared' else i)['sign']
                signal=signs[C:F].reshape(-1,8).mean(1)
                for l in [0,1]:
                    score=r['slow'][i,:,l]
                    check(abs(np.mean((signal-signal.mean())*(score-score.mean()))/(signal.std()*score.std())),q['association'][j][i][l])
                assert np.linalg.matrix_rank(r['basis'][i])==q['width'][j][i]
                f=r['loss'][i,-504:,0,0]
                check(signs[H:N-8].reshape(-1,8).mean(1),a['mean'][i])
                check(r['context'][i,-504::8,0],a['factual'][i])
                for l,col in enumerate(['Random','Sign']):
                    raw.setdefault(label+col+'Cost',[]).append(a['costs'][i,:,l].mean())
                    raw.setdefault(label+col+'Saving',[]).append((f-a['costs'][i,:,l]).mean())
                raw.setdefault(label+'Cost',[]).append(f.mean())
                raw.setdefault(label+'Effort',[]).append(np.mean(np.linalg.norm(r['cmd'][i,H-G:-8,0],axis=-1)**2))
                raw.setdefault(label+'Practice',[]).append(.16*p)
                for key,title in [('factual','Signal'),('random','RandomSignal')]:
                    raw.setdefault(label+title,[]).append(a['orientation'][i]*(a[key][i]@a['mean'][i])/63)
    assert set(raw)==set(extra[k])
    for name,x in raw.items():
        rec=extra[k][name];check(x,rec['raw']);confirm(np.array(x),rec['stats'])
    print(k,'statistics checked',flush=True)
