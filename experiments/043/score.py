import json
from run import *

PHASES={'start':(0,32),'stable':(64,96),'switch':(96,97),'early':(96,104),'late':(104,128),
        'changed':(96,128),'return':(128,129),'back':(128,136),'final':(136,160),'whole':(0,160)}
BOOT=np.random.default_rng(843).integers(20,size=(20000,20))
PAIRS=[(1,0),(1,2),(1,3),(1,4),(0,4),(0,3)]


def desc(x):
    assert x.shape==(20,) and np.isfinite(x).all()
    lo,hi=np.quantile(x[BOOT].mean(1),[.025,.975])
    return [float(x.mean()),float(lo),float(hi),int((x>0).sum()),float(np.median(x)),float(x.min()),int(SEEDS[x.argmin()])]


def per_seed(a,n):
    get=lambda k:a[f'{n}_{k}']
    data=lambda k:np.stack([get(m+k) for m in METHODS])
    pos=get('mapping').astype(int)
    links=data('links')
    peer=pos[np.arange(T)[None,:,None,None],links]
    same=peer//12==pos[None,:,:,None]//12
    near=same&np.isin((peer-pos[None,:,:,None])%12,[1,11])
    sse=data('loss').sum(-1)
    private=get('private').sum(1)
    return dict(loss=sse,private=private,near=near.sum(-1).mean(-1)/2,
                same=same[:,:,:,2].mean(-1),accept=data('accept').mean(-1))


def analyze(items):
    out={}
    phases={}
    for n in SIZES:
        runs=[per_seed(a,n) for a in items]
        get=lambda k:np.stack([v[k] for v in runs])
        sse=get('loss')
        private=get('private')
        phase={}
        t=np.arange(T)
        for p,(a,b) in PHASES.items():
            v=1-sse[:,:,a:b].sum(-1)/private[:,None,a:b].sum(-1)
            phases[n,p]=v
            phase[p]=dict(values=v.tolist(),summary=[desc(x) for x in v.T],
                           differences=[desc(v[:,i]-v[:,j]) for i,j in PAIRS])
            for key,mask in [('near',t>=0),('same',t%2==0),('accept',t%4==2),('offeredSame',t%4==2)]:
                valid=mask&(t>=a)&(t<b)
                if valid.any():
                    value=get('same' if key=='offeredSame' else key)[:,:,valid].mean(-1)
                    phase[p][key]=[desc(x) for x in value.T]
        out[n]=dict(phase=phase,curves=(1-sse/private[:,None]).mean(0).tolist())
    out['interaction']={}
    for p in PHASES:
        z=phases[72,p]-phases[12,p]
        out['interaction'][p]=[desc(z[:,i]-z[:,j]) for i,j in PAIRS]
    return out


if __name__=='__main__':
    out={}
    for case in CASES:
        out[case]=r=analyze([load(seed,case) for seed in SEEDS])
        for n in SIZES:
            print(case,n,METHODS)
            for p,d in r[n]['phase'].items():
                print(p,np.round(np.array(d['summary'])[:,0]*100,2),np.round(np.array(d['differences'])[:2,:3]*100,2).ravel())
            for key in ['near','same','accept','offeredSame','differences']:
                print(key,np.round(r[n]['phase']['changed'][key],4))
        print('interaction',np.round(r['interaction']['changed'][:2],4))
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
