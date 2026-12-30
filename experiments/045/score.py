from run import *
import json

PHASES={'prefix':(0,1,0),'suffix':(0,1,1),'first':(0,1,2),'early':(0,4,2),'late':(4,16,2),
        'changed':(0,16,2),'return':(16,17,2),'back':(16,20,2),'final':(20,32,2),'whole':(0,32,2)}
BOOT=np.random.default_rng(845).integers(20,size=(20000,20))
COUNT=np.stack([(BOOT==j).sum(1) for j in range(20)],axis=1).astype(float)
SPLITS=['all','designated','others']


def describe_all(x):
    assert x.shape[0]==20 and np.isfinite(x).all()
    means=COUNT@x/20
    lo,hi=np.quantile(means,[.025,.975],axis=0)
    return [[float(z.mean()),float(l),float(h),int((z>0).sum()),float(np.median(z)),float(z.min()),int(SEEDS[z.argmin()])] for z,l,h in zip(x.T,lo,hi)]


def analyze(items,condition):
    before=condition=='Stable'
    prefix='' if before else condition+'_'
    get=lambda k:np.stack([[a[prefix+m+'_'+k] for m in METHODS] for a in items])
    loss=get('loss')
    sign=get('sign')
    prev=np.ones_like(sign[:,:,:1]) if before else np.stack([[a[m+'_sign'][-1:] for m in METHODS] for a in items])
    flips=sign!=np.concatenate([prev,sign[:,:,:-1]],2)
    mask=np.stack([a['truth'][S]<0 for a in items])
    target=np.stack([a['truth'][S:] for a in items]) if condition in ('Sensor','Both') else np.ones_like(sign[:,0])
    result={}
    for split,keep in zip(SPLITS,[np.ones_like(mask),mask,~mask]):
        weight=keep[:,None,None,:]
        sse=(loss*weight[...,None]).sum(3)
        error=sse[:,:,:,:2].sum(3)
        curves=1-error/error[:,:1]
        agree=(weight*(target[:,None]==sign)).sum(3)/keep.sum(1)[:,None,None]
        switches=(weight*flips).sum(3)/keep.sum(1)[:,None,None]
        phase={}
        for name,(b,e,k) in ({'stable':(0,16,2)} if before else PHASES).items():
            cost=(sse[:,:,b:e,k] if k!=2 else error[:,:,b:e]).sum(2)
            v=1-cost/cost[:,:1]
            d=dict(values=v.tolist(),summary=describe_all(v),differences=describe_all(v[:,2:3]-v),
                flips=switches[:,:,b:e].sum(2).mean(0).tolist(),agreement=agree[:,:,b:e].mean((0,2)).tolist())
            if k==2:
                ref=sse[:,0,b:e,2].sum(1)
                d['vsPrivate']=describe_all(1-cost/ref[:,None])
                d['privateSaving']=float((1-ref/cost[:,0]).mean())
            phase[name]=d
        result[split]=dict(phase=phase,curves=curves.mean(0).tolist(),agreement=agree.mean(0).tolist(),
                           flips=switches.mean(0).tolist())
    return result


if __name__=='__main__':
    results={}
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        results[case]={}
        for condition in ['Stable',*CONDITIONS]:
            r=results[case][condition]=analyze(items,condition)
            d=r['all']['phase']['stable' if condition=='Stable' else 'early']
            print(case,condition,METHODS)
            print('shared minus all',np.round(np.array(d['differences'])[:,0:3]*100,2))
            print('flips',np.round(d['flips'],3))
            if condition!='Stable':
                for split in SPLITS:
                    print(split,np.round([r[split]['phase'][k]['summary'][2][0]*100 for k in PHASES],2))
                print('designated agreement',np.round(r['designated']['phase']['early']['agreement'],3))
    (BASE/'summary.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
