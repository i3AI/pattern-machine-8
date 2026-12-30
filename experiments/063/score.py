from run import *
import json
WINDOWS=dict(Life=(0,D),First=(0,512),Initial=(3072,S),Shift=(S,S+512),Sparse=(7168,8192),Back=(8192,8704),Return=(11264,D))
METHODS=NAMES[:2]
KEYS=['PitchLearn','PitchCopy','MotionLearn','MotionCopy']
def situations():
    for k in range(2):
        for b in range(2):yield k,b,KEYS[k*2+b]
def names(b):return [v for v in NAMES if v!=('Repeat' if b else 'Wrong')]
def slices(a,k,b):
    score=np.square(a['pred'][k,b]-a['y'][k,:,None]).sum(-1)/(k+1)
    data={}
    for p,(start,end) in WINDOWS.items():
        sel=slice(start,end)
        data[p]=score[sel].mean(0)
        for i,z in enumerate(['last','zs']):
            mask=a[z][k,sel]
            g=a['gate'][k,b,sel,i,:2]
            assert 0<mask.sum()<len(mask)
            data[p+z]=np.stack([g[mask].mean(0),g[~mask].mean(0)])
    for p,mask in [('Write',a['zs'][k]),('Long',(a['age'][k]>=8)&(np.cumsum(a['zs'][k])>0))]:
        data[p]=score[mask].mean(0)
        data[p+'Count']=int(mask.sum())
    data['curve']=score.reshape(-1,256,len(NAMES)).mean(1).T
    return data
draw=np.eye(16)[np.random.default_rng(863).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(draw@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def summarize(rows,b):
    out={}
    for p in rows[0]:
        x=np.stack([r[p] for r in rows])
        if p.endswith('Count'):out[p]=x.tolist()
        elif p=='curve':out[p]={m:x[:,NAMES.index(m)].mean(0).tolist() for m in names(b)}
        elif p.endswith(('last','zs')):
            out[p]={m:dict(on=x[:,0,i].mean(),off=x[:,1,i].mean(),gap=stat(x[:,0,i]-x[:,1,i])) for i,m in enumerate(METHODS)}
        else:
            raw={m:x[:,NAMES.index(m)] for m in names(b)}
            diff={m+'-'+l:stat(raw[m]-raw[l]) for l in METHODS+['Old'] for m in raw if m!=l}
            out[p]=dict(raw={m:y.tolist() for m,y in raw.items()},mean={m:y.mean() for m,y in raw.items()},
                        saving={m:stat(1-y/raw['Zero']) for m,y in raw.items()},diff=diff)
    return out
if __name__=='__main__':
    rows={key:[] for key in KEYS}
    for s in SEEDS:
        a=load(s)
        assert np.isfinite(a['pred']).all() and (a['seed']==s)
        for k,b,key in situations():rows[key].append(slices(a,k,b))
    out={}
    for k,b,key in situations():
        z=out[key]=summarize(rows[key],b)
        print(key,*names(b))
        for p in ['Life','Sparse','Return','Write','Long']:
            print(p,*np.round(list(z[p]['mean'].values()),4),'Carry-Relay',np.round(z[p]['diff']['Carry-Relay'][:4],5))
        for m in METHODS:
            print(m,'misses',[n for n in (['Now','Rate','Regular','Raw','Fast','Wrong','Zero'] if b else ['Repeat','Raw']) if z['Life']['diff'][n+'-'+m][1]<=0])
            if b:
                for p in ['Sparse','Return']:
                    print(p,'saving',np.round(z[p]['saving'][m][:4],4),'gaps',*[round(z[p+i][m]['gap'][1],4) for i in ['last','zs']])
    (BASE/'summary.json').write_text(json.dumps(out,allow_nan=False))
