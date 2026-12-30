from run import *
import json
W=np.eye(12)[np.random.default_rng(879).integers(12,size=(20000,12))].mean(1)
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
spans=dict(Life=(0,N),Early=(0,512),LinkedStart=(0,1536),Broken=(1536,2560),Entry=(1536,1664),LateBroken=(2048,2560),
           Back=(2560,N),Immediate=(2560,2688),LateBack=(3584,N))
kinds=['Linked','Unrelated','Difference']
def stat(x):
    return [x.mean(),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def masks(r):
    t=np.arange(6144);middle=(t>=2048)&(t<4096)
    first=(r['visit']==1)&np.r_[True,np.diff(r['cur'])!=0]
    src=dict(Life=t>=0,Change=middle,Return=t>=4096,First=first&middle,Updated=middle&(r['visit']>=3))
    u=np.arange(N)
    m={n:(u>=lo)&(u<hi) for n,(lo,hi) in spans.items()}
    for n in ('Early','LinkedStart','Back'):m[n+'First']=m[n]&first[2048:]
    return src,m
def row(s,k,d):
    r=read(s,k,d);source,groups=masks(r)
    orig=r['pay'][0].max(-1)[:,None]-r['src_reward'][0]
    raw=r['outcomes'].max(2)[...,None]-r['reward']
    mse=(r['prediction']-r['reward'])**2
    out={}
    for name,m in groups.items():
        assert m.any()
        n=9 if np.flatnonzero(m)[0]>=1536 else 8
        out[name]=dict(count=int(m.sum()),observed=int(r['feedback'][m].sum()),
                       regret=raw[:,m,:n].mean(1),reward=r['reward'][:,m,:n].mean(1),mse=mse[:,m,:n].mean(1))
    for name,m in source.items():
        assert m.any()
        out['Source'+name]=dict(count=int(m.sum()),regret=orig[m,:10 if name=='Life' else 12].mean(0),
                                energy=r['energy'][m].mean(),work=r['work'][m].mean())
    return out
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={key:np.asarray([a[name][key] for a in rows]) for key in rows[0][name]}
        v=raw['regret'];n=v.shape[-1]
        if name.startswith('Source'):
            pairs=[(0,6),(0,4)]+([(10,6)] if n==12 else [])
            p={'Primary':{prior.NAMES[i]+prior.NAMES[j]:stat(v[:,j]-v[:,i]) for i,j in pairs}}
        else:
            pairs=[(0,j) for j in range(1,n)]+[(7,6),(1,4),(4,6)]
            p={label:{NAMES[i]+NAMES[j]:stat(a[:,j]-a[:,i]) for i,j in pairs}
                for label,a in zip(kinds,[v[:,0],v[:,1],v[:,0]-v[:,1]])}
        out[name]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**p)
    return out
def tests(z):
    def win(w,a='ReuseRaw',kind='Linked',tol=0):return bool(z[w][kind][a][1]>-tol)
    checks={'opportunity':win('Early','GivenBlank')}
    checks.update({'early'+m:win('Early','Reuse'+m) for m in ['Raw','Matched','Random','Private','Blank']})
    checks.update(new=win('LinkedStartFirst'),specific=win('Early',kind='Difference'),life=win('Life'),
                  back=win('Back'),broken=win('Broken',tol=.05),null=win('Life',kind='Unrelated',tol=.05),
                  immediate=win('Immediate'),old=win('Immediate','ReuseOld'))
    checks.update({w:win('Source'+w,m,'Primary') for w,m in zip(['Life','First','Updated','Change','Return'],
                  ['DirectRecent','DirectRecent','DirectDOnly','DOldRecent','DOldRecent'])})
    return checks
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    z={key:summarize(*a) for key,a in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for key,v in z.items():
        print(key,'missed',[k for k,x in tests(v).items() if not x])
        for w in ['Early','LinkedStartFirst','Life','Broken','Back','Immediate','LateBack']:
            print(w,np.round(v[w]['means']['regret'][0],3),np.round(v[w]['Linked']['ReuseRaw'][:3],4))
