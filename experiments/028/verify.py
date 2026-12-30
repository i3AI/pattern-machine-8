"""Independent clock, fork, proposal, gate, label and score checks."""
import sys,json
import numpy as np
from run import BASE,SEEDS,METHODS,N,K,execute,params,learner,world,prior
from score import CELLS,WINDOWS,score,load,summarize,aggregate
from pm8.stream import arrivals,keys,event_bank
import diagnose

same=np.testing.assert_array_equal
def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def routing(a,s):
    t=a['times']
    b=a['bounds'][0]
    v=a['log']
    p=a['content']
    y=a['x'][t]
    d=y.shape[1]
    grid=keys(y,np.arange(len(y)),1).astype(int)+32
    cols=np.arange(4*d)
    table=params(s,d)[2][0]
    code=np.bitwise_xor.reduce(table[cols,grid],axis=1)
    hist=lambda x:np.bincount(x,minlength=256)
    limit=0
    alarm=0
    for j in range(5120,b,1024):
        tv=np.abs(hist(code[j-1024:j])/1024-hist(code[j-5120:j-1024])/4096).sum()/2
        close(tv,v[j,3])
        if j<=8192:limit=max(limit,tv*1.75)
        elif tv>limit:
            alarm=j
            break
    assert int(v[b-1,2])==alarm
    assert not np.any(v[:alarm,6])
    if alarm:
        ref=hist(code[alarm-5120:alarm-1024])
        for j in range(alarm,b,1024):
            odds=np.log((ref+1)/(hist(code[j-4096:j])+1))
            ids=np.arange(j,min(j+1024,b))
            values=odds[code[ids[:,None]-np.arange(5,11)]].sum(1)
            close(values,v[ids,5],2e-6)
        assert not v[:alarm+4096,6].any()
    state=a['state']
    close(state[:,12],(state[:,10]+state[:,11])/2)
    same(state[:,6].astype(bool),(state[:,8]>=8)&(state[:,9]>=8)&(state[:,12]>.10))
    mask=v[:,6]>0
    same(p[mask,0],p[mask,3])
    same(p[~mask,0],p[~mask,1])
    same(p[~mask,7],p[~mask,1])
    truth=a['labels']==v[:,7]
    same(p[truth,4],p[truth,3])
    same(p[mask&~truth,4],p[mask&~truth,7])
    assert not p[:,9].any()
    assert np.all(np.diff(v[:b,14])>=0)
    assert not np.any((np.diff(v[:b,14])!=0)&(np.arange(1,b)%1024!=0))
    same(a['labels'][a['query'][-32:]],np.repeat([0,1],16))


def branch_check(a,s):
    times=a['times']
    x=a['x']
    bounds=a['bounds']
    n=bounds[0]
    starts=a['starts'][2*N:]
    stop=a['stop'][2*N:]
    labels=a['labels']
    intervals=[np.arange(b,e) for b,e in zip(bounds,bounds[1:])]
    order=np.r_[np.arange(n),np.concatenate(intervals[::-1])]
    new=np.r_[n,n+np.cumsum(np.diff(bounds)[::-1])].astype(np.int32)
    p,log=learner(s,x[times[order]],new,labels[order])
    same(p.astype('f'),a['content'][order])
    same(log.astype('f'),a['log'][order])
    y=x[times].copy()
    for b,e,k in zip(bounds,bounds[1:],stop):
        y[b:e][times[b:e]>=k]+=3
    p,log=learner(s,y,bounds,labels)
    same(p[a['query'][-32:]],a['forecast'][-32:])
    same(log[a['query'][-32:]],a['state'][-32:])
    p,log=learner(s,x[times],bounds,np.zeros_like(labels))
    same(log.astype('f'),a['log'])
    ids=[0,1,2,3,6,7,8,9]
    same(p[:,ids].astype('f'),a['content'][:,ids])
    assert not np.array_equal(p[:,4:6].astype('f'),a['content'][:,4:6])
    # Same event predictor and width comparison as 027, even on branched probes.
    q,meta,_=prior.learner(s,x[times],bounds,True)
    same(q[:,[1,4,6,5,9]].astype('f'),a['content'][:,[1,2,6,8,9]])
    same(meta[:,2:4],a['log'][:,:2])
    for b,e,k,i in zip(starts,np.r_[starts[1:],len(x)],stop,range(32)):
        t=arrivals(np.vstack([x[starts[0]-128:starts[0]],x[b:e]]))
        same(t[t>=128]-128+b,times[bounds[i]:bounds[i+1]])
        assert times[a['query'][-32+i]]<k


def check(s,cell):
    a=load(s,*cell)
    full=execute(s,*cell)
    for k,v in full.items():same(v,a[k])
    with np.load(diagnose.file(s,*cell)) as r:
        for k,v in diagnose.measure(a,s).items():same(r[k],v)
    x=a['x']
    d=x.shape[1]
    pairs=a['pairs']
    ids=pairs[:,0]*8+pairs[:,1]
    same(ids[-32:-16],ids[-16:])
    assert len(set(ids[-16:]))==16 and not set(ids[:-32]).intersection(ids[-16:])
    same(np.bincount(ids[:-32],minlength=64),48*(~np.isin(np.arange(64),ids[-16:])))
    m=a['m']
    sign=1 if cell[-1]=='AB' else -1
    same(m,sign*np.repeat([1,-1,1,-1],[N,N,K,K]))
    c,q=pairs.T
    g=np.where((cell[1]=='conflict')&(m<0),a['alt'][q],a['g'][q])
    f=a['f'][c]
    if d==1:
        assert a['alt']@a['g']==0
        same(a['answer'][:,0],4*m*f*g)
    else:
        angles=(f+g)*np.pi/4
        close(a['answer'],4*m[:,None]*np.column_stack([np.cos(angles),np.sin(angles)]))
    for i in range(-32,-16):
        b=a['starts'][i]
        u=a['starts'][i+16]
        l=a['stop'][i]-b
        assert a['stop'][i+16]-u==l
        same(x[a['stop'][i]-16:a['stop'][i]],x[a['stop'][i+16]-16:a['stop'][i+16]])
        close(x[b+l]-x[u+l],a['answer'][i]-a['answer'][i+16])
    t=a['times']
    b=a['bounds'][0]
    n=a['starts'][2*N]
    base=t[:b]
    assert np.isfinite(a['content']).all()
    same(base,arrivals(x[:n]))
    tick=np.arange(n-1)
    index=np.searchsorted(base,tick,side='right')-1
    due=tick[(index>=1)&(tick+1-base[index]==base[index]-base[index-1])]
    same(due,a['due'])
    same(index[due],a['pos'])
    routing(a,s)
    pred=np.repeat(x[:n-1,None],len(METHODS),axis=1)
    pred[due]+=a['content'][a['pos']]*a['gains'][due//128,:,None]
    error=((pred-x[1:n,None])**2).sum((0,2))
    r=score(a)
    ok=np.isfinite(r['saved'][-1])
    close(1-error[ok]/error[-1],r['saved'][-1,ok])
    for k,w in enumerate(WINDOWS):
        target=a['stop'][w]
        diff=a['forecast'][w]+x[target-1,None]-x[target,None]
        num=(diff**2).sum((0,2))
        close(1-num/num[-1],r['saved'][k])
    same(r['saved'][4],np.minimum(*r['saved'][2:4]))
    # Independently reconstruct each probe's 1024-tick fit across the fork.
    for h in range(32):
        lo,hi=a['bounds'][h:h+2]
        start=a['starts'][2*N+h]
        end=n+a['stop'][2*N+h]-start-1
        u=np.r_[base[-400:],t[lo:hi]-start+n]
        content=np.concatenate([a['content'][b-400:b],a['content'][lo:hi]])
        cutoff=end//128*128
        ticks=np.arange(cutoff-1024,cutoff)
        q=u.searchsorted(ticks,side='right')-1
        assert q.min()>0
        val=content[q].astype(float)
        val[ticks+1-u[q]!=u[q]-u[q-1]]=0
        obs=np.vstack([x[cutoff-1024:min(n,cutoff+1)],x[start:start+max(0,cutoff-n+1)]])
        y=np.diff(obs,axis=0)
        fitted=(val*y[:,None]).sum((0,2))/((val**2).sum((0,2))+.001*y.size)
        fitted[6]=fitted[0]
        last=u.searchsorted(end,side='right')-1
        close(a['probe_gain'][h],fitted*(end+1-u[last]==u[last]-u[last-1]),1e-6)
    if s==SEEDS[0]:
        branch_check(a,s)


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for cell in CELLS:check(s,cell)
    else:
        for k in ['runs','diagnostics']:assert len(list((BASE/k).glob('*.npz')))==160
        main=json.loads((BASE/'summary.json').read_text())['results']
        diag=json.loads((BASE/'diagnostic.json').read_text())
        for cell in CELLS:
            key=' '.join(cell)
            assert main[key]==summarize(*cell)
            assert diag[key]==diagnose.summarize(cell)
        same(aggregate(main),json.loads((BASE/'summary.json').read_text())['versus_always'])
        print('Verified 160 lifetimes, 5120 new and 15360 familiar continuations and all decisions.')
