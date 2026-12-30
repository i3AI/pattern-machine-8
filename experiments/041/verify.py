"""Independent replay of the saved predictions, search, online fits and scoring."""
import json
import numpy as np
from run import BASE,CASES,SEEDS,load,forecasts,components,masks,records


def solve(a):
    return np.linalg.solve(a[...,:-1,:-1]+np.eye(a.shape[-1]-1),a[...,:-1,-1:])[...,0]


def moment(x,y):
    z=np.concatenate([x,y[...,None]],axis=-1)
    return z.swapaxes(-1,-2)@z


def overlap(d):
    scale=np.zeros_like(d)
    for i,j in [(0,1),(0,2),(1,2)]:
        x,z=d[...,i],d[...,j]
        norm=(x*x+z*z).cumsum(-1)
        rat=np.divide((x*z).cumsum(-1)*2,norm,out=np.zeros_like(norm),where=norm>0)
        for h in (i,j):scale[...,h]=np.maximum(scale[...,h],rat)
    return np.concatenate((d,d*scale),axis=-1)


def replay(items):
    n=len(items)*2
    raw=[]
    for a in items:
        for v in (a['raw'],a['raw'][a['order']]):
            d=v[:,a['perm']].copy()
            u,w=np.argsort(a['perm'])[[0,6]]
            d[4096:12288,[u,w]]=d[4096:12288,[w,u]]
            raw.append(d.reshape(128,128,12))
    raw=np.stack(raw)
    m=n*12
    def data(k):return np.concatenate([a[k] for a in items]).reshape(m,128,-1)
    priority=np.repeat(np.stack([a['priority'] for a in items]),2,0).reshape(m,11)
    p,coef,wts,joint=map(data,['links','coeff','weights','direct'])
    hist=np.zeros((m,12,10,10))
    local=np.zeros((m,6,6))
    o=np.zeros((m,7,7))
    j=np.zeros((m,54,54))
    score=np.zeros((m,12))
    last=np.full((m,12),-1)
    i=np.arange(m)[:,None]
    ids=np.arange(m)
    worst=0.
    for t in range(128):
        ranks=score[i,priority].copy()
        ages=last[i,priority].copy()
        for h in (0,1):
            top=ranks.argmax(1)
            assert np.array_equal(priority[ids,top],p[:,t,h])
            ranks[ids,top]=-np.inf
            ages[ids,top]=129
        assert np.array_equal(priority[ids,ages.argmin(1)],p[:,t,2])
        c=p[:,t]
        last[i,c]=t
        g=hist[i,c]
        a=solve(local)
        b=solve(g)
        b[:,:,:5]-=solve(g[:,:,[0,1,2,3,4,9]][:,:,:,[0,1,2,3,4,9]])
        h=solve(o)
        r=solve(o[:,[0,1,2,6]][:,:,[0,1,2,6]])
        v=solve(j)
        for got,ref in [(np.column_stack([a,b.reshape(m,27)]),coef[:,t]),(np.column_stack([h,r]),wts[:,t]),(v,joint[:,t])]:
            worst=max(worst,np.abs(got-ref).max())
            assert worst<1e-8,worst
        obs=raw[:,t]
        past=np.stack([obs[:,q:q+121].transpose(0,2,1) for q in range(4)],-1).reshape(m,121,4)
        x=np.concatenate((np.ones((m,121,1)),past),axis=-1)
        links=past[(i//12)*12+c]
        z=np.concatenate([np.tile(x[:,None],(1,3,1,1)),links],axis=-1)
        d=np.einsum('mktj,mkj->mtk',z,b)
        full=np.zeros((m,121,53))
        full[:,:,:5]=x
        for k in range(3):
            for lag in range(4):full[ids,:,5+c[:,k]*4+lag]=links[:,k,:,lag]
        if t in [32,96]:
            # At the first issue, vary all future values and every inaccessible source.
            altered=obs[0].copy()
            altered[4:]+=10
            altered[:,np.setdiff1d(np.arange(12),[0,*c[0]])]-=17
            l=np.r_[1.,altered[:4,0]]
            changes=np.array([np.r_[l,altered[:4,q]]@wt for q,wt in zip(c[0],b[0])])
            np.testing.assert_allclose(overlap(changes[None])[0]@h[0],overlap(d[:1])[0,0]@h[0],atol=1e-10)
        target=obs[:,7:].transpose(0,2,1).reshape(m,121)
        res=target-np.einsum('mtj,mj->mt',x,a)
        improvement=(res**2).mean(1)[:,None]-((res[:,:,None]-d)**2).mean(1)
        score*=.95
        score[i,c]=.5*(score[i,c]+improvement)
        hist[i,c]=.8*g+moment(z,np.repeat(target[:,None],3,1))
        local=.8*local+moment(x,target)
        o=.8*o+moment(overlap(d),res)
        j=.8*j+moment(full,target)
    return worst


def score(a,b,ref,k):
    y,l,d,direct=components(a,k)
    p=a['links'][k].astype(int)
    novel,pair,nb=masks(a,k)
    for u in range(12):
        first=np.full(12,128)
        for j in range(12):
            visits=np.where(p[u]==j)[0]
            if len(visits):first[j]=visits[0]
        for dims,mask in [(3,novel),(2,pair)]:
            _,idx=np.unique(np.sort(p[u,:,:dims],axis=-1),axis=0,return_index=True)
            fresh=np.isin(np.arange(128),idx)
            if dims==3:fresh&=np.max(first[p[u]],axis=1)<np.arange(128)
            np.testing.assert_array_equal(fresh,mask[u])
    w=a['weights'][k]
    foreign=b['weights'][k]
    for q in range(3 if k==0 else 1):
        pred=forecasts((y,l,d,direct),w,foreign,q)
        x=d.copy()
        if q==1:x[...,1]=0
        if q==2:x[...,1]=.1*d[...,1]+.9*d[...,0]
        f=overlap(x)
        def read(wt):
            return [l+np.einsum('...ij,...j->...i',f,wt[...,:6]),l+np.einsum('...ij,...j->...i',x,wt[...,6:])]
        independent=np.stack([*read(w),l+x.sum(-1),l+x[...,0],l+x.mean(-1),l+x[...,0]+x[...,1],direct,l,
                              *read(w[:,32:33]),*read(foreign[:,32:33])],-1)
        np.testing.assert_allclose(independent,pred,atol=1e-10)
        loss=((independent-y[...,None])**2)
        t=np.broadcast_to(np.arange(128),novel.shape)
        groups={'life':t>=0,'novel':novel,'pair':pair&novel,'neighbors':nb,'after':novel&(t>=32),
                'late':(t>=80)&(t<96),'final':t>=112,'change':t==32,'return':t==96,'issue':novel}
        if q:groups={['','Silence','Echo'][q]:novel}
        for key,mask in groups.items():
            block=loss[mask]
            total=(block[:,0] if key=='issue' else block.reshape(-1,12)).sum(0)
            expected=ref[key][int(a['seed'])-84100]
            size=8 if expected[8] is None else 12
            np.testing.assert_allclose(1-total[:size]/total[7],expected[:size],atol=1e-10)


if __name__=='__main__':
    summary=json.loads((BASE/'summary.json').read_text())
    assert len(list((BASE/'runs').glob('*.npz')))==40
    init=records()
    for j,c in enumerate(CASES):
        items=[load(s,c) for s in SEEDS]
        for a,z in zip(items,init[20*j:20*j+20]):
            for k,v in z.items():np.testing.assert_array_equal(v,a[k])
        for start in range(0,20,5):
            print(c,start,replay(items[start:start+5]),flush=True)
        r=summary[c]
        for a in items:
            b=load(int(a['seed']),CASES[1-j])
            for k,name in enumerate(['real','shuffled']):score(a,b,r[name]['seeds'],k)
        seeds=r['real']['seeds']
        for i,method in enumerate(['Overlap','Rank']):
            vals=np.array(seeds['novel'],float)
            delta=vals[:,i]-vals[:,3]
            rng=np.random.default_rng(841)
            boot=np.mean(rng.choice(delta,(20000,20)),1)
            np.testing.assert_allclose([delta.mean(),*np.percentile(boot,[2.5,97.5])],r['diff'][method+'First'][:3])
            for idx in range(20):
                assert all(seeds[key][idx][h]>0 for key,h in [('life',i),('novel',i),('late',i),('final',8+i)])==r['tests'][method]['joint'][idx]
        print(c,'measurements, contact sets, matched interventions and scores verified',flush=True)
