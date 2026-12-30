import json
from run import *

BOOT=np.random.default_rng(842).integers(len(SEEDS),size=(20000,len(SEEDS)))
PHASES={'stable':(0,16),'whole':(0,64),'change':(16,17),'return':(48,49),
        'late':(32,48),'final':(48,64),'shock':(16,20),'recovery':(48,52)}


def desc(x):
    x=np.asarray(x)
    assert x.shape==(20,) and np.isfinite(x).all()
    lo,hi=np.quantile(x[BOOT].mean(1),[.025,.975])
    return [float(x.mean()),float(lo),float(hi),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def analysis(items):
    phase={}
    curves={}
    for age in AGES:
        def group(key):
            return np.stack([[a[f'{age}_{k}_{key}'] for k in range(6)] for a in items])
        loss=group('loss')
        assert np.all(loss[:,:,:,:,4]==loss[:,:1,:,:,4])
        curves[age]=[]
        coverage=group('coverage')
        share=group('focalShare')
        visits=group('visits')
        sse=loss.sum(2)
        for k in range(6):
            v=sse[:,k]
            q=1-v/v[:,:,4:5]
            curves[age].append(dict(savings=q.mean(0).tolist(),coverage=coverage[:,k].mean((0,1)).tolist(),
                focal=share[:,k].mean((0,1)).tolist(),visits=visits[:,k].mean((0,1)).tolist()))
        for label,(start,end) in PHASES.items():
            seg=slice(age+start,age+end)
            total=sse[:,:,seg].sum(2)
            val=1-total/total[:,:,4:5]
            phase.setdefault(label,{})[age]=dict(
                values=val.tolist(),summary=[[desc(v) for v in x.T] for x in val.transpose(1,0,2)],
                coverage=[desc(x) for x in coverage[:,:,:,seg].mean((2,3)).T],
                focal=[desc(x) for x in share[:,:,:,seg].mean((2,3)).T],
                visits=visits[:,:,:,seg].mean((0,2,3)).tolist(),
                advantage=[desc(x) for x in (val[:,:,0]-val[:,:,1]).T],
                vsSum=[desc(x) for x in (val[:,:,0]-val[:,:,2]).T])
    diffs={}
    for label in PHASES:
        short,long=[np.array(phase[label][age]['values']) for age in AGES]
        effect=long[:,:,0]-short[:,:,0]
        diffs[label]=d=dict(practice=[desc(x) for x in effect.T])
        for k in range(1,6):
            d[k]=dict(
                interaction=desc(effect[:,k]-effect[:,0]),
                penalty=[desc(a[:,0,0]-a[:,k,0]) for a in (short,long)],
                relative=[desc((a[:,k,0]-a[:,k,1])-(a[:,0,0]-a[:,0,1])) for a in (short,long)])
        d['density']=[desc(a[:,4,0]-a[:,2,0]) for a in (short,long)]
    return dict(phase=phase,curves=curves,diffs=diffs)


if __name__=='__main__':
    out={}
    for case in CASES:
        r=out[case]=analysis([load(s,case) for s in SEEDS])
        print(case)
        for age in AGES:
            p=r['phase']['stable'][age]
            print(age,'stable, Rank First Sum Old coverage focal')
            print(np.round(np.column_stack((np.array(p['summary'])[:,:4,0],np.array(p['coverage'])[:,0],np.array(p['focal'])[:,0])),4))
            print('advantages',np.round(np.array(p['advantage'])[:,:3],4))
            for label in ('whole','change','late','return','final'):
                print(label,np.round(np.array(r['phase'][label][age]['summary'])[:,0,0],4))
        for k in (2,4): print(KINDS[k],r['diffs']['stable'][k])
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
