"""Score prospective switching separately from the content saved at first return."""
import json
import numpy as np
from run import BASE,B,N,PACKET,MODELS,DOMAINS
from audit import load

SEEDS=range(81500,81520)
SLICES=((0,1),(0,32),(0,128),(128,512))


def savings(loss):
    return 1-loss/loss[-1]


def metrics(s,d):
    r=load(s,d)
    with np.load(BASE/'checks'/f'{s}_{d}.npz') as f:
        checks=dict(f)
    loss=r['packet_loss'].reshape(len(MODELS),32,-1)
    main=[savings(loss[:,j:k].sum((1,2))) for j,k in [(0,32),(8,10),(19,21)]]
    main.append(savings(r['return_loss']))
    ev=r['event_loss']
    choices=np.repeat(r['selected'][:,0].ravel(),PACKET)
    ids=r['stored'][21,0]
    labels=r['label']
    distinct=bool(min(labels)>=0 and labels[0]!=labels[1])
    per=[]
    original=[]
    time=[]
    counts=[]
    immediate=[]
    for j in (0,1):
        events=r['events'][j::2]
        subset=ev[:,j::2]
        per.append([savings(subset[:,:,start:end].sum((1,2))) for start,end in SLICES])
        original.append(checks['by_rule'][j,2+labels[j]] if labels[j]>=0 else 0.)
        actual=ids[labels[j]] if labels[j]>=0 else -2
        found=[np.flatnonzero(choices[t:t+512]==actual) for t in events]
        seen=[int(q[0]) for q in found if len(q)]
        time.append(seen)
        counts.append(len(events))
        immediate.append(sum(k==0 for k in seen))
    combined=[savings(ev[:,:,k:l].sum((1,2))) for k,l in SLICES]
    hits=(r['stored'][21,0]==int(checks['incumbent'])).any()
    saved_before=checks['by_rule'][0,int(checks['slot'])]
    bank=r['stored'][:,0]
    edits=np.array([len(set(row[row>=0])-set(last[last>=0])) for last,row in zip(bank,bank[1:])])
    return dict(main=np.stack(main),per=np.array(per),combined=np.stack(combined),
                original=np.array(original),distinct=distinct,time=time,events=counts,
                immediate=immediate,kept=hits,earlier=saved_before,edits=edits.sum(),
                later_edits=edits[21:].sum(),incumbent=int(checks['incumbent']),
                occupancy=(bank>=0).sum(1).mean(),counts=checks['counts'],whole=checks['by_rule'][:,-1])


def summarize(d):
    m=[metrics(s,d) for s in SEEDS]
    def col(name):
        return np.stack([r[name] for r in m])
    ids=np.random.default_rng(815).integers(len(m),size=(20000,len(m)))
    def ci(x):
        return [x.mean(),*np.quantile(x[ids].mean(1),[.025,.975])]
    main,per,combined,original=map(col,['main','per','combined','original'])
    returns=main[:,3]
    content=col('distinct')&(original>=.30).all(1)
    deploy=(per[:,:,3,0]>=.30).all(1)
    both=content&deploy
    keep=col('kept')
    paired={MODELS[k]:ci(returns[:,0]-returns[:,k]) for k in [1,2,3,5]}
    share=returns[:,0].mean()/returns[:,5].mean()
    ok=dict(latest=paired['latest'][1]>0,one_slot=paired['one'][1]>0,
            informed=returns[:,5].mean()>0 and share>=.8,
            lifetime=(main[:,0,0]-main[:,0,3]).mean()>=-.03,
            readers=both.sum()>=16,rapid=combined[:,2,0].mean()>=.30)
    times=[sum([r['time'][j] for r in m],[]) for j in (0,1)]
    def failures(mask):
        return np.array(SEEDS)[~mask].tolist()
    return dict(passed=bool(all(ok.values())),gates={k:bool(v) for k,v in ok.items()},
                immediate_pass=bool(combined[:,0,0].mean()>=.30),
                mean={k:col(k).mean(0).tolist() for k in ['main','per','combined','original','earlier',
                      'whole','edits','later_edits','occupancy']},
                paired=paired,returns=ci(returns[:,0]),share=share,
                distinct=int(col('distinct').sum()),content=int(content.sum()),deployed=int(deploy.sum()),
                both=int(both.sum()),failed=failures(both),kept=int(keep.sum()),
                earlier_count=int((col('earlier')>=.30).sum()),
                stored_count=(original>=.30).sum(0).tolist(),
                events=col('events').sum(0).tolist(),ticks=col('counts').sum(0).tolist(),
                first=col('immediate').sum(0).tolist(),seen=[len(t) for t in times],
                median=[float(np.median(t)) if t else None for t in times],
                worst=int(np.array(SEEDS)[original[:,0].argmin()]))


if __name__=='__main__':
    results={d:summarize(d) for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=MODELS,slices=SLICES,results=results),indent=2)+'\n')
    for d,r in results.items():
        print(d,{k:v for k,v in r.items() if k not in ['mean','failed']})
        for k,v in r['mean'].items():
            print(k,np.round(np.array(v)*(1 if k in ['edits','later_edits','occupancy'] else 100),3))
