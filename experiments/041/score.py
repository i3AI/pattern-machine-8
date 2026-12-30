import json
from run import *

BOOT=np.random.default_rng(841).integers(20,size=(20000,20))


def describe(x):
    x=np.asarray(x)
    if not np.isfinite(x).all():return None
    return [float(x.mean()),*np.quantile(x[BOOT].mean(1),[.025,.975]).tolist(),
            *np.quantile(x,[.25,.5,.75]).tolist(),int((x>0).sum())]


def measure(a,b,k):
    parts=components(a,k)
    novel,pair,nb=masks(a,k)
    t=np.broadcast_to(np.arange(T),novel.shape)
    sets={'life':t>=0,'novel':novel,'pair':novel&pair,'neighbors':nb,'novelNeighbors':nb&novel,
          'after':novel&(t>=32),'change':t==32,'return':t==96,
          'earlyChange':(t>=32)&(t<36),'earlyReturn':(t>=96)&(t<100),
          'late':(t>=80)&(t<96),'final':t>=112,'initial':(t>=16)&(t<32),
          'post':t>=32,'familiar':~novel,'anyPair':pair}
    counts={z:int(h.sum()) for z,h in sets.items()}
    def losses(probe):
        p=forecasts(parts,a['weights'][k],b['weights'][k],probe)
        err=p-parts[0][...,None]
        return err,(err**2).sum(2)
    err,loss=losses(0)
    sums={z:loss[h].sum(0) for z,h in sets.items()}
    sums['issue']=(err[novel,0,:]**2).sum(0)
    sums['variance']=err.var(axis=2).sum((0,1))*H
    if k==0:
        for j in (1,2):
            _,v=losses(j)
            sums[PROBES[j]]=v[novel].sum(0)
            sums[PROBES[j]+'After']=v[sets['after']].sum(0)
    return dict(counts=counts,sums=sums,blocks=loss.sum(0))


def summarize(items):
    counts={z:[a['counts'][z] for a in items] for z in items[0]['counts']}
    sums={z:np.stack([a['sums'][z] for a in items]) for z in items[0]['sums']}
    val={}
    for z,x in sums.items():
        den=sums['life'] if z=='variance' else x
        val[z]=np.divide(x[:,7:8]-x,den[:,7:8],out=np.full_like(x,np.nan),where=den[:,7:8]>0)
    for z in val:
        if z not in ('after','post','change','return','earlyChange','earlyReturn','late','final','SilenceAfter','EchoAfter'):
            val[z][:,8:]=np.nan
    stats={z:[describe(v) for v in x.T] for z,x in val.items()}
    def clean(arr):
        return np.where(np.isfinite(arr),arr,None).tolist()
    pooled={z:clean((x[:,7:8].sum(0)-x.sum(0))/((sums['life'] if z=='variance' else x)[:,7].sum() or np.nan)) for z,x in sums.items()}
    for z in pooled:
        if stats[z][8] is None:pooled[z][8:]=[None]*4
    blocks=np.stack([a['blocks'] for a in items])
    curve=1-blocks/blocks[:,:,7:8]
    curve[:,:32,8:]=np.nan
    return val,dict(stats=stats,pooled=pooled,counts=counts,curve=clean(curve.mean(0)),
        seeds={z:clean(x) for z,x in val.items()})


def decide(v,s):
    diff={}
    def compare(label,x):
        diff[label]=describe(x)
        return diff[label]
    tests={}
    for i in (0,1):
        name=METHODS[i]
        joint=(v['life'][:,i]>0)&(v['novel'][:,i]>0)&(v['late'][:,i]>0)&(v['final'][:,8+i]>0)
        transfer=(v['after'][:,10+i]>0)&(v['final'][:,8+i]>0)
        passed=dict(life=v['life'][:,i].mean()>=.05,novel=v['novel'][:,i].mean()>=.05,
            vsSum=compare(name+'Sum',v['novel'][:,i]-v['novel'][:,2])[1]>0,
            vsFirst=compare(name+'First',v['novel'][:,i]-v['novel'][:,3])[1]>0,
            vsMean=compare(name+'Mean',v['life'][:,i]-v['life'][:,4])[1]>0,
            directLife=compare(name+'DirectLife',v['life'][:,i]-v['life'][:,6])[0]>=-.03,
            directNovel=compare(name+'DirectNovel',v['novel'][:,i]-v['novel'][:,6])[0]>=-.03,
            order=compare(name+'Order',v['life'][:,i]-s['life'][:,i])[0]>=.05,
            shuffle=s['life'][:,i].mean()>=-.03,issue=v['issue'][:,i].mean()>0,
            pair=v['pair'][:,i].mean()>0,late=v['late'][:,i].mean()>0,
            old=v['final'][:,8+i].mean()>0,joint=joint.sum()>=16)
        switched=dict(positive=v['after'][:,10+i].mean()>0,
            relative=compare(name+'Transfer',v['after'][:,10+i]-v['after'][:,8+i])[0]>=-.03,
            joint=transfer.sum()>=16)
        tests[name]=dict(ordinary={k:bool(b) for k,b in passed.items()},joint=joint.tolist(),
                         transfer={k:bool(b) for k,b in switched.items()},both=transfer.tolist())
        compare(name+'EchoCost',v['Silence'][:,i]-v['Echo'][:,i])
        compare(name+'Genuine',v['novel'][:,i]-v['Silence'][:,i])
    normal=compare('real',v['novel'][:,0]-v['novel'][:,1])
    echo=compare('echo',v['Echo'][:,0]-v['Echo'][:,1])
    compare('life',v['life'][:,0]-v['life'][:,1])
    tests['extra']=dict(real=normal[0]>=.02 and normal[1]>0,echo=echo[0]>=.05 and echo[1]>0,
        cost=diff['OverlapEchoCost'][0]<=.03)
    return tests,diff


if __name__=='__main__':
    out={}
    for i,c in enumerate(CASES):
        samples=[[],[]]
        for seed in SEEDS:
            a=load(seed,c)
            b=load(seed,CASES[1-i])
            for k in (0,1):samples[k].append(measure(a,b,k))
        v,r=summarize(samples[0])
        s,h=summarize(samples[1])
        tests,diff=decide(v,s)
        tests['extra']['genuine']=diff['OverlapGenuine'][0]>=(.03 if i==0 else -.02)
        out[c]=dict(real=r,shuffled=h,tests=tests,diff=diff)
        print(c,tests['extra'],flush=True)
        for n in METHODS[:2]:
            print(n,[k for k,b in tests[n]['ordinary'].items() if not b],sum(tests[n]['joint']),tests[n]['transfer'],sum(tests[n]['both']))
        for key in ['life','novel','issue','pair','late','final','after','Echo','Silence','earlyChange','earlyReturn']:
            print(key,np.round(v[key].mean(0)*100,2))
        for key in ['real','echo','OverlapTransfer','RankTransfer','OverlapGenuine','OverlapEchoCost']:
            print(key,np.round(diff[key][:3],4))
        print('counts', {k:sum(x) for k,x in r['counts'].items()})
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
