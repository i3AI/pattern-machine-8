from run import *
import json
W=np.eye(16)[np.random.default_rng(874).integers(16,size=(20000,16))].mean(1)
def stats(x):
    return [float(x.mean()),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),float(np.median(x)),float(x.min()),SEEDS[int(x.argmin())]]
def windows(signal):
    i=np.arange(N);z=dict(Life=i>=0)
    for j,name in enumerate(('Start','Change','Return')):
        q=i-1024*j
        z[name]=(q>=0)&(q<1024)
        z[name+'Early']=(q>=0)&(q<128)
        z[name+'Late']=(q>=512)&(q<1024)
    z['Useful']=z['Change']&signal
    z['Independent']=z['Change']&~signal
    return z
def all_options(a):
    return (a['commands']*a['y'][:,None]).sum(2)
def row(a,r):
    i=np.arange(N);u=a['requested'];w=r['win']
    regret=all_options(a).max(1)[:,None]-r['reward']
    mse=(r['pred']-r['reward'])**2
    kept=r['keep'][i,:,u];hit=w==u[:,None];false=(w>=0)&~hit
    def subset(mask):
        x=regret[mask].mean(0)
        return dict(regret=x,saving=100*(1-x/x[12]),payoff=r['reward'][mask].mean(0),mse=mse[mask].mean(0),
                    kept=100*kept[mask].mean(0),hit=100*hit[mask].mean(0),false=100*false[mask].mean(0),count=int(sum(mask)))
    return {k:subset(m) for k,m in windows(a['signal']).items()},regret.reshape(-1,128,14).mean(1),r['effort'].mean()
def summarize(n,d):
    vals=[row(draw(s,n,d),read(s,n,d)) for s in SEEDS]
    out={'effort':[x[2] for x in vals],'curve':np.mean([x[1] for x in vals],0).tolist()}
    for key in vals[0][0]:
        data={k:np.array([a[0][key][k] for a in vals]) for k in vals[0][0][key]}
        y=data['saving'];num=13 if key=='Life' or key.startswith('Start') else 14
        out[key]={'raw':{k:a.tolist() for k,a in data.items()},'means':{k:a.mean(0).tolist() for k,a in data.items()},
                  'stats':{NAMES[i]:stats(y[:,i]) for i in range(num)},
                  'vs':{NAMES[i]:stats(y[:,0]-y[:,i]) for i in range(1,num)}}
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    print(NAMES)
    z={}
    for n in SIZES:
        for d,name in enumerate(DOM):
            k=name+str(n);r=z[k]=summarize(n,d)
            print(k,flush=True)
            for key in ['Life','Start','Change','ChangeEarly','ReturnEarly','Return']:
                print(key,np.round(r[key]['means']['saving'],2))
            for key in ['Change','Life']:
                print(key,'vs lower',np.round([v[1] for v in r[key]['vs'].values()],2))
            for name in ['kept','hit','false']:print(name,np.round(r['Useful']['means'][name],2))
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
