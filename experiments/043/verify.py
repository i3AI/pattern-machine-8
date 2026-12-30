"""Check routing independently with Python lists. Refit issued forecasts in batches."""
from score import *


def route(a,n):
    s=settings(int(a['seed']),n)
    get=lambda k:a[f'{n}_{k}']
    pos=get('mapping')
    np.testing.assert_array_equal(pos,s['mapping'])
    assert np.array_equal(pos[:32],pos[128:])
    assert np.all(pos//12==pos[0]//12)
    assert np.all(np.sort(pos,axis=1)==np.arange(n))
    for method in METHODS:
        links=get(method+'links').astype(int).tolist()
        gain=get(method+'gain').tolist()
        accept=get(method+'accept').tolist()
        assert np.isfinite(get(method+'loss')).all()
        if method=='Full':
            for i,order in enumerate(s['priority']):
                ids=[j+int(j>=i) for j in order.tolist()]
                score=[0.]*n
                last=[-1]*n
                for t in range(T):
                    k=sorted(ids,key=score.__getitem__,reverse=True)[:2]
                    k.append(min((j for j in ids if j not in k),key=last.__getitem__))
                    assert k==links[t][i] and not accept[t][i]
                    score=[x*.95 for x in score]
                    for j,g in zip(k,gain[t][i]):
                        score[j]=(score[j]+g)*.5
                        last[j]=t
            continue
        keep=[[] for i in range(n)]
        score=[[0.,0.] for i in range(n)]
        pool=[(s['members'][i].tolist() if method=='Group' else list(range(n))) for i in range(n)]
        for i in range(n):
            opts=[v for v in pool[i] if v!=i]
            for h in [0,1]:keep[i].append(opts.pop(int(s['u'][h,i]*len(opts))))
        for t in range(0,T,2):
            old=keep
            keep=[]
            for i in range(n):
                src=old[i][0]
                if method=='Shuffle':src=s['shuffle'][t//2,src]
                ban=[i]+old[i]
                options=[j for j in pool[i] if j not in ban]
                chosen=options[int(s['u'][2+t//2,i]*len(options))]
                ok=False
                if method in ('Ask','Shuffle') and t%4==2:
                    for v in old[src]:
                        if v not in ban:
                            chosen=v
                            ok=True
                            break
                k=old[i]+[chosen]
                assert k==links[t][i]==links[t+1][i]
                assert accept[t][i]==ok and not accept[t+1][i]
                g=score[i]+[0.]
                for u in [t,t+1]:
                    g=[(x*.95+y)*.5 for x,y in zip(g,gain[u][i])]
                order=sorted(range(3),key=g.__getitem__,reverse=True)[:2]
                keep.append([k[h] for h in order])
                score[i]=[g[h] for h in order]
    if n==12:
        for k in ['links','loss','gain','sample']:
            np.testing.assert_array_equal(get('Draw'+k),get('Group'+k))


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def replay(items,n):
    get=lambda k:np.concatenate([a[f'{n}_{k}'] for a in items],axis=1)
    m=n*len(items)
    raw=get('raw').astype(float)
    ids=np.arange(m)[:,None]
    base=ids//n*n
    private=np.zeros((m,6,6))
    windows=np.lib.stride_tricks.sliding_window_view(raw,4,axis=2)[:,:,:H]
    local=[]
    for t in range(T):
        x=np.concatenate([np.ones((m,H,1)),windows[t]],2)
        v=np.concatenate([x,raw[t,:,7:,None]],2)
        local.append((x@solve(private)[...,None])[...,0])
        private=.8*private+v.swapaxes(1,2)@v
    local=np.array(local)
    residual=raw[:,:,7:]-local
    np.testing.assert_allclose(local[:,:,Q],get('local'),atol=1e-10)
    np.testing.assert_allclose((residual**2).sum(-1),get('private'),atol=1e-9)
    for method in METHODS:
        edge=np.zeros((m,n,10,10))
        top=np.zeros((m,4,4))
        links=get(method+'links')
        gains=[]; samples=[]; losses=[]
        for t,c in enumerate(links):
            if method!='Full' and t%2==0:edge[ids[:,0],c[:,2]]=0
            moments=edge[ids,c]
            # Regress each contacted history with and without the peer.
            small=moments[...,[0,1,2,3,4,9],:][...,[0,1,2,3,4,9]]
            x=np.concatenate([np.ones((m,H,1)),windows[t]],2)
            z=windows[t,base+c]
            fit=solve(moments)
            d=(x@(fit[:,:,:5]-solve(small)).swapaxes(1,2))+((z@fit[:,:,5:,None])[...,0]).swapaxes(1,2)
            error=residual[t]-(d@solve(top)[...,None])[...,0]
            losses.append((error**2).sum(1))
            samples.append(raw[t,:,Q+7]-error[:,Q])
            gains.append(((residual[t,:,:,None]**2-(residual[t,:,:,None]-d)**2)).mean(1))
            y=np.broadcast_to(raw[t,:,None,7:,None],(m,3,H,1))
            v=np.concatenate([np.broadcast_to(x[:,None],(m,3,H,5)),z,y],3)
            edge[ids,c]=.8*moments+v.swapaxes(2,3)@v
            u=np.concatenate([d,residual[t,:,:,None]],2)
            top=.8*top+u.swapaxes(1,2)@u
        for k,obs in [('loss',losses),('gain',gains),('sample',samples)]:
            np.testing.assert_allclose(get(method+k),obs,atol=1e-9,rtol=1e-10)


if __name__=='__main__':
    files=list((BASE/'runs').glob('*.npz'))
    assert len(files)==40
    out=json.loads((BASE/'summary.json').read_text())
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        for a,s in zip(items,SEEDS):
            assert a['seed']==s and a['case']==case
            for n in SIZES:route(a,n)
            unmap=lambda n:np.take_along_axis(a[f'{n}_raw'],np.argsort(a[f'{n}_mapping'],axis=1)[:,:,None],axis=1)
            np.testing.assert_array_equal(unmap(72)[:,:12],unmap(12))
        for n in SIZES:
            for p,(b,e) in PHASES.items():
                r=out[case][str(n)]['phase'][p]
                ratio=np.array([[1-a[f'{n}_{m}loss'][b:e].sum()/a[f'{n}_private'][b:e].sum()
                                for m in METHODS] for a in items])
                np.testing.assert_allclose(ratio,r['values'],atol=1e-12)
                for z,(i,j) in zip(r['differences'],PAIRS):
                    x=ratio[:,i]-ratio[:,j]
                    bounds=np.percentile(np.average(x[BOOT],1),[2.5,97.5])
                    np.testing.assert_allclose(z[:3],[x.mean(),*bounds],atol=1e-12)
            print(case,n,'routing, timings, restoration and contrasts verified',flush=True)
            for j in range(0,len(items),4):replay(items[j:j+4],n)
            print(case,n,'all fitted forecasts, gains and errors verified',flush=True)
