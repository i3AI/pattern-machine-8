from run import *
import json
boot=np.random.default_rng(912).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,)
    l,h=np.quantile(v[boot].mean(1),[.025,.975])
    return dict(mean=v.mean(),lo=l,hi=h,median=np.median(v),wins=int(sum(v>0)),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def field(m):
    return dict(mse=m.mean(0).tolist(),diff=[stat(v-m[:,0]) for v in m.T],gain=[stat(m[:,8]-v) for v in m.T])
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
    s=load(i);given=s['ports'][7]
    far=np.delete(np.arange(2,n,4),1)
    which=dict(All=np.arange(n),Short=np.array([6]),Far=far,Relay=np.arange(1,n,2))
    counts=np.full(nb,64);counts[edges[1:]-1]-=1
    out={}
    moves=np.zeros((8,nb))
    moves[:,:-1]=np.mean(abs(s['ports'][:,1:])!=abs(s['ports'][:,:-1]),2)
    for name,idx,group in windows(n):
        ix=which[group]
        def roll(a):return a[:,idx][:,:,ix].mean(2).sum(1)/counts[idx].sum()
        out[name]=dict(loss=roll(s['loss']),sign=roll(s['wrong']),swaps=moves[:,idx[idx<nb-1]].mean(1))
    code=s['cases'][:,0];pop=s['counts'];freq=pop/pop.sum()
    loss=s['fork']/64
    allsite=loss.mean(3)
    two=np.take_along_axis(loss,((2*s['pair']+2)%n)[:,None,None,:],axis=3).mean(3)
    results={}
    for label,err in [('All',allsite),('Pair',two),('Rest',(n*allsite-2*two)/(n-2))]:
        alive=err[:,0]-err[:,1];frozen=err[:,2]-err[:,3]
        outcomes=np.stack([alive,frozen,alive-frozen],2)
        curves=np.array([outcomes[code==j].mean(0) if pop[j] else np.zeros((32,3)) for j in range(4)])
        policy=1000*(freq[2]*curves[2]-freq[1]*curves[1])
        results[label]=(policy,curves)
    early=allsite[:,0,0]-allsite[:,1,0]
    harmed=(early<0)&(code==2)
    held=allsite[harmed,:,-8:].mean(2)
    late=held[:,0]-held[:,1];delta=late-held[:,2]+held[:,3]
    return out,dict(results=results,counts=pop,samples=np.bincount(code,minlength=4),
        injury=np.bincount(code[early<0],minlength=4),harmed=[len(held),late.sum(),delta.sum(),sum(late>0)])
SPANS={'first':slice(1),'early':slice(1,8),'mid':slice(8,24),'late':slice(24,32),'all':slice(None)}
def make():
    assert len(list((BASE/'runs').glob('*.npz')))==24
    z={}
    for off,n in enumerate([16,48]):
        r=[one(2*k+off) for k in range(12)]
        for name,_,_ in windows(n):
            get=lambda key:np.array([a[0][name][key] for a in r])
            v=get('loss');d=field(v)
            d.update(sign=get('sign').mean(0).tolist(),swaps=get('swaps').mean(0).tolist(),opp=stat(v[:,6]-v[:,7]))
            z[str(n)+'-'+name]=d
        get=lambda key:np.array([a[1][key] for a in r])
        t=z[str(n)+'-branch']={key:get(key).tolist() for key in ('counts','samples','injury','harmed')}
        for label in ('All','Pair','Rest'):
            p=np.stack([a[1]['results'][label][0] for a in r]);c=np.stack([a[1]['results'][label][1] for a in r])
            means=[]
            for j in range(4):
                valid=get('counts')[:,j]>0
                means.append(c[valid,j].mean(0).tolist() if valid.any() else None)
            b=t[label]=dict(classes=means,curve=p.mean(0).tolist())
            for w,sl in SPANS.items():
                b[w]=list(map(stat,p[:,sl].mean(1).T))
    def loss(n,w):return np.array(z[f'{n}-Far-{w}']['diff'][1]['values'])
    z['growth']=[stat(loss(48,w)-loss(16,w)) for w in ('equal','late')]
    (BASE/'summary.json').write_text(json.dumps(z,indent=1,allow_nan=False)+'\n')
    return z
def fmt(a):return '%.6f [%.6f, %.6f] %d'%(a['mean'],a['lo'],a['hi'],a['wins'])
if __name__=='__main__':
    z=make()
    for n in (16,48):
        t=z[str(n)+'-branch']
        for key in ('counts','samples','injury','harmed'):print(n,key,np.sum(t[key],0),np.min(t[key],0))
        for w in SPANS:print(w,*map(fmt,t['All'][w]))
        for label in ('Pair','Rest'):print(label,*map(fmt,t[label]['late']))
        print('classes',np.round(np.array(t['All']['classes'])[:,-8:].mean(1),6))
        for w in ['Far-late','Far-equal','Far-all','A-late','B-late','Return-late','Return-first','Return-early','Short-late','Text-all','Ink-all','Life-all']:
            h=z[str(n)+'-'+w]
            print(n,w,np.round(h['mse'],4),fmt(h['diff'][1]))
            if w=='Far-late':
                print('swaps',np.round(h['swaps'],4),'sign',np.round(h['sign'],4))
                for j in range(2,9):print(NAMES[j],fmt(h['diff'][j]))
    print(*map(fmt,z['growth']))
