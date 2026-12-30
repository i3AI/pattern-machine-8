from run import *
import json
PRICE=.0001
weights=np.eye(16)[np.random.default_rng(875).integers(16,size=(20000,16))].mean(1)
def stats(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def windows(a):
    t=np.arange(N);mid=(t>=1024)&(t<2048)
    z=dict(Life=t>=0,Start=t<1024,Change=mid,Return=t>=2048,EarlyChange=mid&(t<1152),EarlyReturn=(t>=2048)&(t<2176))
    for key,mask in [('Repeated',a['repeat']),('Varying',~a['repeat'])]:
        z[key]=mask&(t>=64);z['Change'+key]=mid&mask
    return z
def pay(a):return (a['commands']*a['y'][:,None]).sum(-1)
def row(s,n,d):
    a=draw(s,n,d);r=read(s,n,d)
    regret=pay(a).max(1)[:,None]-r['reward']
    loss=regret+r['work'][:,ROUTE]
    cost=loss+PRICE*r['energy'][:,ROUTE]
    win=r['win'];hit=win==a['requested'][:,None]
    raw={}
    for key,m in windows(a).items():
        i=m&a['signal']
        raw[key]=dict(count=int(m.sum()),useful=int(i.sum()),regret=regret[m].mean(0),loss=loss[m].mean(0),priced=cost[m].mean(0),
            work=r['work'][m].mean(0),energy=r['energy'][m].mean(0),hit=hit[i].mean(0)*100,wrong=((win>=0)&~hit)[i].mean(0)*100,
            mse=((r['pred'][m]-r['reward'][m])**2).mean(0))
    return raw
def summarize(n,d):
    rows=[row(s,n,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={k:np.array([z[name][k] for z in rows]) for k in rows[0][name]}
        tab=dict(raw={k:v.tolist() for k,v in raw.items()},means={k:v.mean(0).tolist() for k,v in raw.items()})
        comp={}
        for key,pairs in [('regret',[(i,7) for i in [0,1,2,3,4,6,8]]+[(1,5),(1,0),(3,0),(1,4)]),
                          ('loss',[(1,0),(1,2),(1,4),(3,0),(3,2),(3,1)]),
                          ('priced',[(3,0),(3,2),(3,1),(1,0)])]:
            for i,j in pairs:
                if i==8 and name in ('Life','Start','Repeated','Varying'):continue
                comp[key+NAMES[i]+NAMES[j]]=stats(raw[key][:,j]-raw[key][:,i])
        for i in (1,3):
            comp['price'+NAMES[i]]=stats((raw['loss'][:,0]-raw['loss'][:,i])/(raw['energy'][:,i]-raw['energy'][:,0]))
        tab['pairs']=comp;out[name]=tab
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==64
    z={}
    for n in SIZES:
        for d,key in enumerate(DOM):
            z[key+str(n)]=summarize(n,d)
            print(key,n,flush=True)
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
