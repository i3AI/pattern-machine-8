from run import *
import json
boot=np.random.default_rng(911).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,)
    l,h=np.quantile(v[boot].mean(1),[.025,.975])
    return dict(mean=v.mean(),lo=l,hi=h,median=np.median(v),wins=int(sum(v>0)),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def field(m):
    return dict(mse=m.mean(0).tolist(),diff=[stat(v-m[:,0]) for v in m.T],gain=[stat(m[:,10]-v) for v in m.T])
def windows(n):
    h=cuts(n)
    for v,name in enumerate(['A','Text','B','Ink','Return']):
        l,r=h[v:v+2]
        for w,a,b in [('all',l,r),('first',l,l+1),('early',l+1,l+8),('late',r-32,r),('equal',l+192,l+224)]:
            if v%2 and w!='all':continue
            yield name+'-'+w,np.arange(a,b),('All' if v%2 else 'Far')
    for w,a,b in [('all',0,h[1]),('equal',192,224),('late',h[1]-32,h[1])]:
        for group in ('Far','Short','All','Relay'):
            yield group+'-'+w,np.concatenate([np.arange(a+x,b+x) for x in h[:5:2]]),group
    yield 'Life-all',np.arange(h[-1]),'All'
def one(i):
    k,n=cfg(i);edges=cuts(n);nb=edges[-1]
    s=load(i);given=s['ports'][8]
    far=np.delete(np.arange(2,n,4),1)
    which=dict(All=np.arange(n),Short=np.array([6]),Far=far,Relay=np.arange(1,n,2))
    counts=np.full(nb,64);counts[edges[1:]-1]-=1
    loss=s['loss'].copy();wrong=s['wrong'].astype(float)
    loss[:,edges[1:]-1]-=s['cross'];wrong[:,edges[1:]-1]-=s['miss']
    correct=(abs(s['ports'][:,:,(far-2)//2])==given[:,(far-2)//2]).mean(2)
    out={}
    for name,idx,group in windows(n):
        ix=which[group]
        def roll(a):return a[:,idx][:,:,ix].mean(2).sum(1)/counts[idx].sum()
        delta=(s['muted']-s['loss'][0])[idx][:,ix].mean()/64
        out[name]=dict(loss=roll(loss),sign=roll(wrong),mute=delta,match=correct[:,idx].mean(1),
            swaps=s['stats'][:,idx,3].mean(1)/(n//4))
    adv=s['stats'][0,1:,4];use=s['stats'][0,:-1,3]>0
    actual=adv[use]/(64*n)
    stats=s['stats'][:4].sum(1)
    info=dict(blocks=nb,eligible=int(use.sum()),bad=int(sum(actual<0)),cost=actual.mean(),
        total=stats[:,0],sign=stats[:,1],swaps=stats[:,3],predicted=stats[:,2],
        early=out['B-early']['loss'],late=out['B-late']['loss'])
    return out,info
def make():
    assert len(list((BASE/'runs').glob('*.npz')))==24
    data={}
    for off,n in enumerate([16,48]):
        results=[one(2*k+off) for k in range(12)]
        for name,idx,group in windows(n):
            get=lambda key:np.array([x[0][name][key] for x in results])
            d=field(get('loss'))
            d.update(sign=get('sign').mean(0).tolist(),match=get('match').mean(0).tolist(),
                mute=stat(get('mute')),swaps=get('swaps').mean(0).tolist(),
                opp=[stat(get('loss')[:,m]-get('loss')[:,8]) for m in (6,9)])
            data[str(n)+'-'+name]=d
        get=lambda key:np.array([x[1][key] for x in results])
        a={'future':stat(get('cost'))}
        for key in ['blocks','eligible','bad','total','sign','swaps','predicted']:
            a[key]=get(key).sum(0).tolist()
        data[str(n)+'-diag']=a
    def diff(n,w):return np.array(data[str(n)+'-Far-'+w]['diff'][6]['values'])
    data['growth']=[stat(diff(48,w)-diff(16,w)) for w in ['equal','late']]
    (BASE/'summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    return data
def fmt(a):return '%.5f [%.5f, %.5f] %d'%(a['mean'],a['lo'],a['hi'],a['wins'])
if __name__=='__main__':
    z=make()
    for n in (16,48):
        for w in ['Far-late','Far-equal','A-late','B-late','Return-late','B-first','B-early','Return-first','Return-early','Short-late','All-all','Relay-late','Text-all','Ink-all','Life-all']:
            h=z[str(n)+'-'+w]
            print(n,w,np.round(h['mse'],4),'vs F',fmt(h['diff'][6]))
            if w=='Far-late':
                print('match',np.round(h['match'],4),'swaps',h['swaps'],'mute',fmt(h['mute']))
                print('sign',np.round(h['sign'],4))
                for j in range(1,11):print(NAMES[j],fmt(h['diff'][j]))
                print('Given',*[fmt(a) for a in h['opp']])
            if w=='B-late':print('vs locked',fmt(h['diff'][5]))
        print(z[str(n)+'-diag'])
    print(*map(fmt,z['growth']))
