import json
from run import *

PHASES={'first':(96,97),'early':(96,104),'late':(104,128),'changed':(96,128),
        'return':(128,129),'back':(128,136),'final':(136,160),'whole':(96,160)}
PAIRS={'old':[(1,0),(1,2),(1,3),(1,4),(2,0),(4,0)],
       'new':[(3,0),(3,2),(3,1),(4,0),(4,2),(1,0),(2,0)]}
BOOT=np.random.default_rng(844).integers(20,size=(20000,20))


def desc(x):
    x=np.asarray(x)
    assert x.shape==(20,) and np.isfinite(x).all()
    l,h=np.quantile(x[BOOT].mean(1),[.025,.975])
    return [float(x.mean()),float(l),float(h),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def analyze(items,c):
    get=lambda k:np.stack([a[c+'_'+k] for a in items])
    data=lambda k:np.stack([get(m+'_'+k) for m in METHODS[c]],axis=1)
    loss=data('loss').sum(-1)
    private=get('private').sum(-1)
    pos=np.stack([a['mapping'][CUT::2] for a in items]).astype(int)
    ids=data('links')[:,:,:,:,2]
    trial=np.take_along_axis(pos[:,None],ids,axis=3)
    same=trial//12==pos[:,None]//12
    near=same & np.isin((trial-pos[:,None])%12,[1,11])
    gain=data('gain')[:,:,1::2,:,2]
    phase={}
    for p,(b,e) in PHASES.items():
        b-=CUT;e-=CUT
        v=1-loss[:,:,b:e].sum(-1)/private[:,None,b:e].sum(-1)
        d=phase[p]=dict(values=v.tolist(),summary=[desc(x) for x in v.T],
                        differences=[desc(v[:,i]-v[:,j]) for i,j in PAIRS[c]])
        for key,z in [('same',same),('near',near),('gain',gain)]:
            if key=='gain' and e-b<2:continue
            d[key]=[desc(x) for x in z[:,:,b//2:(e+1)//2].mean((2,3)).T]
    return dict(phase=phase,curves=(1-loss/private[:,None]).mean(0).tolist())


if __name__=='__main__':
    results={}
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        practice=[1-a['practice_loss'].sum(1)/a['practice_private'].sum(1) for a in items]
        results[case]=dict(practice=np.mean(practice,0).tolist())
        for c in METHODS:
            r=results[case][c]=analyze(items,c)
            print(case,c,METHODS[c])
            for p,d in r['phase'].items():
                print(p,np.round(np.array(d['summary'])[:,0]*100,2))
            print('changed',np.round(r['phase']['changed']['differences'],5))
            for k in ('same','near','gain'):
                print(k,np.round(np.array(r['phase']['changed'][k])[:,0],6))
    (BASE/'summary.json').write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
