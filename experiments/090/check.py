from score import *
from audit import near
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9)
weights=np.bincount((np.arange(20000)[:,None]*12+np.random.default_rng(890).choice(12,(20000,12))).ravel(),minlength=240000).reshape(-1,12)/12
def interval(v):
    return [v.mean(),*np.quantile(weights@v,[.025,.975]),int((v>0).sum()),np.median(v),np.min(v),int(SEEDS[np.argmin(v)])]
def independent(r):
    mode=r['mode']
    n=mode.shape[-1]
    out={w:np.zeros(mode.shape,bool) for w in 'Life First Late Return Following Lag Stable Private Novel'.split()}
    for k,life in enumerate(mode):
        seen=set();visited=np.zeros((n,2),bool);last=np.zeros(n);returning=np.zeros(n,bool)
        for t,row in enumerate(life):
            prev=life[max(t-1,0)];change=row!=prev
            past=visited[np.arange(n),row]
            last[change]=t
            returning[change]=past[change]
            for w,mask in zip(out,[True,t<32,t>=384,change&past,returning&(last<t)&(t-last<=3),
                                   change&past&(r['lag'][k]>0),t-last>=4,r['shock'][k,t],past.all() and row.tobytes() not in seen]):
                out[w][k,t]=mask
            seen.add(row.tobytes());visited[np.arange(n),row]=True
    return out
def collect(i,values,diagnosis):
    n,link=job(i);z=read(i);r=world(i);samples=json.loads((BASE/f'examples{i}.json').read_text())
    assert len(samples)==96
    m=independent(r)
    fx=np.load(BASE/f'effects{i}.npy')
    np.testing.assert_equal(z['mode'],z['active']^z['linked' if link else 'ind'])
    assert np.all(z['teach']//4==np.arange(4))
    assert (np.sort(z['meta'][:,:,2:],axis=-1)==np.arange(8)).all()
    for e in samples:
        k,b,j=e['seed'],e['b'],e['site']
        assert m[e['event']][k,b,j]
        eq(e['input'],r['y'][k,b,j,:,:6]);eq(e['target'],r['y'][k,b,j,:,6:])
        eq(e['forecast'],z['prediction'][b,k,:,j]);eq(e['choice'],z['choice'][b,k,:,j])
        eq(e['adv'],fx[k,b,j,0]);eq(e['effect'],fx[k,b,j,1])
        eq(sum(e['parts']),e['p'][0])
        near(e['p'],z['p'][b,k,:,j]);near(e['d'],z['d'][b,k,:,j])
    axes=(1,0,3,2)
    loss=[]
    for ch in range(2):
        p=z['prediction'][...,ch].transpose(1,0,3,2,4).astype(float)
        loss.append((p-r['y'][:,:,:,None,:,6+ch])**2)
    hidden=np.where(r['label'][:,:,:,None,:]==0,loss[1],loss[0]).sum(-1)/T
    switches=z['choice'].transpose(1,3,2,0,4).reshape(12,n,M,-1)
    delta=np.diff(switches,prepend=switches[:,:,:,:1],axis=3)!=0
    last=np.zeros_like(z['write']);last[1:]=z['write'][:-1]
    fields=dict(Hidden=hidden,Full=((loss[0]+loss[1])*.5).mean(-1),
                Switch=delta.reshape(12,n,M,B,T).mean(-1).transpose(0,3,1,2),
                Override=((z['d']>0)!=z['write']).transpose(axes),
                ReadChange=(z['read']!=last).transpose(axes),WriteChange=(z['write']!=last).transpose(axes))
    for j,domain in enumerate(['Text','Ink']):
        key=domain+str(n)
        diag={}
        for w,mask in m.items():
            v=values[key][i%2][w]
            rows=mask&(np.arange(n)%2==j)
            eq(v['count'],rows.sum((1,2)))
            assert min(v['count'])>0
            def agg(a):return np.stack([v0[r0].mean(0) for v0,r0 in zip(a,rows)])
            for name,a in fields.items():eq(v[name],agg(a))
            stats=agg(fx)
            eq(stats[:,4],np.array(v['Override'])[:,0])
            diag[w]=dict(raw=stats.tolist(),**{name:interval(col) for name,col in zip(['advice','write','best','readRate','writeRate'],stats.T)})
        diagnosis.setdefault(key,[]).append(diag)
        print(key,link,'advice, write vs own, best, rates')
        for w in ['Life','Lag','Private','Novel']:
            print(w,*[np.round(diag[w][name][:3],5) for name in ['advice','write']],np.round(np.array(diag[w]['raw']).mean(0)[2:],4))
def main():
    raw=json.loads((BASE/'raw.json').read_text());z=json.loads((BASE/'summary.json').read_text())
    diag={}
    for i in range(4):collect(i,raw,diag)
    for k,v in z.items():
        for w,stats in v.items():
            for field,items in stats.items():
                if field=='count':continue
                a=np.array([data[w][field] for data in raw[k]])
                eq(a.mean(1),items['means'])
                for name,vals in items.items():
                    if name=='means':continue
                    first,second=(0,NAMES.index(name[2:])) if name.startswith('vs') else {'ToldPool':(8,7),'LocalPool':(2,7),'ReadSolo':(1,3),'LocalSolo':(2,3)}[name]
                    left,right=a[:,:,second]-a[:,:,first]
                    for p,q in zip(vals,[left,right,left-right]):eq(p,interval(q))
    (BASE/'diagnosis.json').write_text(json.dumps(diag,allow_nan=False))
if __name__=='__main__':main()
