"""Evaluate deployment and the first accepted reader independently."""
import json
import numpy as np
from run import BASE,DOMAINS,MODES,RULES,LENGTH,B

SEEDS=range(81400,81420)
WINDOWS=dict(total=(0,32),stable=(15,19),gap=(19,23),returning=(23,24),late=(29,32))


def load(s,d,m):
    with np.load(BASE/'runs'/f'{s}_{d}_{m}.npz') as data:
        return dict(data)


def curves(r):
    return 1-r['mse']/r['ref'][:,None],1-r['old_mse'][:,:3]/r['old_ref'][:,:3]


def metrics(r):
    live,old=curves(r)
    def pooled(a,b,ref):
        error=r['old_mse'][a:b,:3] if ref else r['mse'][a:b]
        base=r['old_ref'][a:b,:3] if ref else r['ref'][a:b,None]
        return 1-error.sum(0)/base.sum(0)
    def first_two(a,b):
        good=live[a:b]>=.30
        pairs=good[1:]&good[:-1]
        return np.where(pairs.any(0),pairs.argmax(0)+a,-1)
    marked=(r['first'][:,:3]!=0).any(2)
    start=np.where(marked.any(0),marked.argmax(0),-1)
    active=r['active'][:,:3]
    changed=np.any(active[1:]!=active[:-1],axis=2)&np.any(active[1:]!=0,axis=2)
    return dict(live=live,old=old,
                saved=np.stack([pooled(a,b,False) for a,b in WINDOWS.values()]),
                original=np.stack([pooled(a,b,True) for a,b in WINDOWS.values()]),
                first=start,early=(start>=0)&(start*B<=r['onset']),
                replacements=changed.sum(0)-(start>=0),
                acquisition=first_two(int(np.ceil(r['onset']/B)),19),recovery=first_two(23,LENGTH))


def summarize(d,m):
    rows=[load(s,d,m) for s in SEEDS]
    items=[metrics(r) for r in rows]
    arrays={k:np.stack([a[k] for a in items]) for k in items[0]}
    saved,old=arrays['saved'],arrays['original']
    ids=np.random.default_rng(814).integers(len(rows),size=(20000,len(rows)))
    def ci(v):
        return [v.mean(),*np.quantile(v[ids].mean(1),[.025,.975])]
    mean=saved.mean(0)
    result={k:arrays[k].mean(0).tolist() for k in ['live','old','saved','original','replacements']}
    result.update(early=arrays['early'].sum(0).tolist(),adoptions=(arrays['first']>=0).sum(0).tolist(),
                  latest=ci(saved[:,0,0]-saved[:,0,3]),calendar=ci(saved[:,0,0]-saved[:,0,4]),
                  moving=ci(old[:,4,0]-old[:,4,1]),lock=ci(saved[:,0,0]-saved[:,0,2]),
                  live_count=(saved>=.30).sum(0).tolist(),
                  old_count=(old>=.30).sum(0).tolist())
    for k in ('first','acquisition','recovery'):
        start=arrays[k]
        origins=np.array([r['onset']/B for r in rows])[:,None] if k!='recovery' else 23
        times=(start-origins).T
        result[k]=[dict(median=float(np.median(t[j>=0])) if np.any(j>=0) else None,
                       censored=np.array(SEEDS)[j<0].tolist()) for t,j in zip(times,start.T)]
    success=(old[:,1]>=.30)&(old[:,4]>=.30)
    result['both']=success.sum(0).tolist()
    result['first_failures']=np.array(SEEDS)[~success[:,0]].tolist()
    result['live_failures']=np.array(SEEDS)[(saved[:,[1,4],0]<.30).any(1)].tolist()
    result['worst']=int(np.array(SEEDS)[old[:,4,0].argmin()])
    gates=dict(acquired=all(result['live_count'][k][0]>=16 for k in (1,4)),
               informed=all(mean[k,0]>=mean[k,5]-.05 for k in (1,4)),
               total=result['latest'][0]>=-.03,early=result['early'][0]<=1,
               gap=mean[2,0]>=-.05,calendar=m=='immediate' or result['calendar'][1]>0,
               original=result['both'][0]>=16)
    result['gates']={k:bool(v) for k,v in gates.items()}
    result['passed']=all(result['gates'].values())
    result['uninterrupted']=result['live_count'][3][0]>=16
    return result


if __name__=='__main__':
    results={d:{m:summarize(d,m) for m in MODES} for d in DOMAINS}
    (BASE/'summary.json').write_text(json.dumps(dict(models=RULES,windows=WINDOWS,results=results),indent=2)+'\n')
    for d in DOMAINS:
        for m,r in results[d].items():
            print(d,m,r['gates'],'first both',r['both'],'live',np.array(r['live_count'])[:,0])
            print('deployed',np.round(np.array(r['saved'])*100,2))
            print('first',np.round(np.array(r['original'])[[1,3,4]]*100,2))
            print('median recovery',[(a['median'],len(a['censored'])) for a in r['recovery']])
            print('adoption',r['first'][0],'replacements',r['replacements'],'anchors vs moving',r['moving'])
