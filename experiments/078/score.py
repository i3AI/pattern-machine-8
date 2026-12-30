from run import *
import json
P=np.eye(12)[np.random.default_rng(878).integers(12,size=(20000,12))].mean(1)
cases={m+str(k):(k,d) for k in [8,32] for d,m in enumerate(['Motion','Tone'])}
def stat(x):
    return [x.mean(),*np.percentile(P@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def masks(r):
    t=np.arange(N);mid=(t>=2048)&(t<4096)
    new=r['visit']==1
    first=new&np.r_[True,np.diff(r['cur'])>0]
    ticks=(t+1)*12-np.r_[0,r['ends']][r['cur']]
    return dict(Life=t>=0,Start=t<2048,Change=mid,Return=t>=4096,EarlyChange=mid&(t<2176),
                EarlyReturn=(t>=4096)&(t<4224),First=first&mid,New=new&mid,Repeat=~new&mid,
                Updated=(r['visit']>=3)&mid,Short=first&mid&(ticks<=6),Long=first&mid&(ticks>6),AllFirst=first)
def row(s,k,d):
    r=read(s,k,d)
    cost=r['pay'].max(2)[...,None]-r['reward']
    out={}
    for key,m in masks(r).items():
        assert m.any()
        n=10 if key in ('Start','Life','AllFirst') else 12
        out[key]=dict(regret=cost[:,m,:n].mean(1),reward=r['reward'][:,m,:n].mean(1),
            mse=((r['pred'][:,m,:n]-r['reward'][:,m,:n])**2).mean(1),
            count=int(m.sum()),work=r['work'][m].mean(),energy=r['energy'][m].mean(),
            hit=(r['win'][m]>0).mean(),gain=np.take(r['fast'][:,:,:6,4],np.flatnonzero(m)//64,axis=1).mean(1))
    return out
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={key:np.asarray([a[name][key] for a in rows]) for key in rows[0][name]}
        v=raw['regret']
        pairs=[(i,j) for i in (0,1) for j in range(v.shape[-1]) if i!=j]+[(3,6),(6,7)]+([] if v.shape[-1]==10 else [(6,10),(6,11)])
        labels=['Shared','Private','Difference']
        p={label:{NAMES[i]+NAMES[j]:stat(a[:,j]-a[:,i]) for i,j in pairs}
           for label,a in zip(labels,[v[:,0],v[:,1],v[:,0]-v[:,1]])}
        out[name]=dict(raw={x:y.tolist() for x,y in raw.items()},means={x:y.mean(0).tolist() for x,y in raw.items()},**p)
    return out
def decision(z,m):
    def test(w,j='Recent',world='Shared',margin=0,arm=m):
        return z[w][world][arm+j][1]>-margin
    a=m[0]
    return dict(opportunity=test('First',arm='Given'),first=test('First'),delay=test('First',a+'Delay'),
                specific=test('First',world='Difference'),life=test('Life'),episodes=test('Updated',a+'Only'),
                private=test('Updated','Local','Private'),cost=test('Life',world='Private',margin=.05),
                earlyChange=test('EarlyChange'),earlyReturn=test('EarlyReturn'),
                oldChange=z['Change']['Shared']['Recent'+a+'Old'][2]<0,
                oldReturn=z['Return']['Shared']['Recent'+a+'Old'][2]<0)
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    Z={key:summarize(*args) for key,args in cases.items()}
    (BASE/'summary.json').write_text(json.dumps(Z,allow_nan=False))
    for key,z in Z.items():
        print(key)
        for m in NAMES[:2]:print(m,'fails',[n for n,x in decision(z,m).items() if not x])
        for w in ('First','Short','Long','New','Life','Updated','EarlyChange','EarlyReturn','Change','Return'):
            print(w,' '.join(f'{x:.4f}' for x in z[w]['means']['regret'][0]),np.round(z[w]['Shared']['DirectRecent'][:3],4))
