from run import *
import json

PHASES={'prefix':(0,1,0),'suffix':(0,1,1),'first':(0,1,2),'early':(0,4,2),'late':(4,16,2),
        'changed':(0,16,2),'return':(16,17,2),'back':(16,20,2),'final':(20,32,2),'whole':(0,32,2)}
BOOT=np.random.default_rng(846).integers(20,size=(20000,20))
COUNT=np.stack([(BOOT==j).sum(1) for j in range(20)],axis=1).astype(float)
SPLITS=['all','designated','others']
LEARN=['Sign','Own','Shared','Shuffle','Repair']


def desc(x):
    assert x.shape[0]==20 and np.isfinite(x).all()
    low,high=np.quantile(COUNT@x/20,[.025,.975],axis=0)
    return [[float(v.mean()),float(l),float(h),int((v>0).sum()),float(np.median(v)),float(v.min()),int(SEEDS[v.argmin()])] for v,l,h in zip(x.T,low,high)]


def orientation(a,c):
    cfg=config(int(a['seed']))
    m=np.tile(np.eye(3),(32,N,1,1))
    if c in ('Mix','Both'):m[:16]=cfg['mixing'].swapaxes(1,2)
    if c=='Sign':m[:16,cfg['mask']]*=-1
    return m


def analyze(items,c):
    masks=np.stack([config(int(a['seed']))['mask'] for a in items])
    loss=np.stack([[a[c+'_'+m+'_loss'] for m in METHODS] for a in items])
    target=np.stack([orientation(a,c) for a in items])
    fits=np.stack([[a[c+'_'+m+'_matrix'] for m in LEARN] for a in items])
    init=np.stack([[a[m+'_matrix'][-1] if m!='Repair' else np.tile(np.eye(3),(N,1,1)) for m in LEARN] for a in items])
    prev=np.concatenate([init[:,:,None],fits[:,:,:-1]],2)
    updates=np.linalg.norm(fits-prev,axis=(-2,-1))>1e-10
    dist=np.linalg.norm(fits-target[:,None],axis=(-2,-1))/np.sqrt(3)
    raw=np.linalg.norm(target-np.eye(3),axis=(-2,-1))/np.sqrt(3)
    out={}
    for name,mask in zip(SPLITS,[np.ones_like(masks),masks,~masks]):
        w=mask[:,None,None]
        sse=(loss*w[...,None]).sum(3)
        total=sse.sum(3)
        agg=lambda x:(x*w).sum(3)/mask.sum(1)[:,None,None]
        curve=1-total/total[:,:1]
        locked=1-total[:,8]/total[:,7]
        phase={}
        for p,(b,e,k) in PHASES.items():
            cost=(sse[:,:,b:e,k] if k!=2 else total[:,:,b:e]).sum(2)
            saved=1-cost/cost[:,:1]
            repair=1-cost[:,8]/cost[:,7]
            phase[p]=dict(values=saved.tolist(),summary=desc(saved),diff=desc(saved[:,4:5]-saved),
                repair=desc(repair[:,None])[0],repairValues=repair.tolist(),
                acceptance=agg(updates)[:,:,b:e].mean((0,2)).tolist(),
                distance=agg(dist)[:,:,b:e].mean((0,2)).tolist(),raw=float(agg(raw[:,None])[:,:,b:e].mean()))
        out[name]=dict(phase=phase,curve=curve.mean(0).tolist(),repairCurve=locked.mean(0).tolist())
    return out


if __name__=='__main__':
    results={}
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        results[case]={}
        for c in CONDITIONS:
            r=results[case][c]=analyze(items,c)
            d=r['all']['phase']['early']
            print(case,c,np.round(np.array(d['summary'])[:,0]*100,2),'locked',np.round(np.array(d['repair'][:3])*100,2))
            if c in ('Mix','Sign'):
                print('Shared minus others',np.round(np.array(d['diff'])[:,:3]*100,2))
                for subset in SPLITS:
                    print(subset,np.round([r[subset]['phase'][p]['summary'][4][0]*100 for p in PHASES],2))
            print('at changed addresses',np.round(r['designated']['phase']['early']['distance'],3))
    (BASE/'summary.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
