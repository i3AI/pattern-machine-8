"""Replay, holdout, schedule, feature, branch-isolation and baseline audits."""
import sys,json,itertools
import numpy as np
from run import BASE,SEEDS,METHODS,N,K,execute,params,learner,world
from score import CELLS,WINDOWS,score,load,summarize
from pm8.stream import arrivals,keys,event_bank
from pm8.trace import feedback,long_bank
import diagnose

same=np.testing.assert_array_equal
def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def features(a,s):
    x=a['x']
    times=a['times']
    n=a['bounds'][0]
    grid=keys(x[times[:n]],np.arange(n),1).astype(int)+32
    table=params(s,x.shape[1])[2]
    cols=np.arange(grid.shape[1])
    for k in range(15,n,577):
        counts=[]
        for whole in (False,True):
            h=np.zeros(128,int)
            for p,ab in enumerate(itertools.combinations(range(4),2)):
                v=cols if whole else cols[np.isin(cols//x.shape[1],ab)]
                codes=np.bitwise_xor.reduce(table[p,v,grid[k-10:k-4,v]],axis=1)
                np.add.at(h,codes%128,np.where(codes>127,-1,1))
            counts.append(np.count_nonzero(h))
        same(a['meta'][k,4:6],counts)


def parity(a,s):
    t=a['times'][:a['bounds'][0]]
    y=a['x'][t]
    local,src,slots,cost=event_bank(a['x'],t)
    same(slots,a['meta'][:len(t),2])
    same(src>=0,a['meta'][:len(t),3])
    same(local,a['content'][:len(t),5])
    same(cost,a['meta'][:len(t),0])
    ref=feedback(y,local,slots,src,s)
    close(ref['content'][:,0],a['content'][:len(t),2],2e-6)
    direct,budget=long_bank(y)
    same(direct[:,0],a['content'][:len(t),8])
    same(budget,a['meta'][:len(t),1].sum())


def branch_check(a,s):
    times=a['times']
    x=a['x']
    bounds=a['bounds']
    n=bounds[0]
    starts=a['starts'][2*N:]
    stop=a['stop'][2*N:]
    # Reverse probe evaluation order, then tamper with every answer and later input.
    intervals=[np.arange(b,e) for b,e in zip(bounds,bounds[1:])]
    order=np.r_[np.arange(n),np.concatenate(intervals[::-1])]
    new=np.r_[n,n+np.cumsum(np.diff(bounds)[::-1])].astype(np.int32)
    p,_,_=learner(s,x[times[order]],new)
    same(p.astype('f'),a['content'][order])
    y=x[times].copy()
    for b,e,k in zip(bounds,bounds[1:],stop):
        y[b:e][times[b:e]>=k]+=3
    p,_,_=learner(s,y,bounds)
    same(p[a['query'][-32:]],a['forecast'][-32:])
    for b,e,k,i in zip(starts,np.r_[starts[1:],len(x)],stop,range(32)):
        t=arrivals(np.vstack([x[starts[0]-128:starts[0]],x[b:e]]))
        same(t[t>=128]-128+b,times[bounds[i]:bounds[i+1]])
        assert times[a['query'][-32+i]]<k


def check(s,cell):
    a=load(s,*cell)
    full=execute(s,*cell)
    for k,v in full.items():same(v,a[k])
    with np.load(diagnose.file(s,*cell)) as r:
        for k,v in diagnose.replay(a,s).items():same(r[k],v)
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
    valid=a['query']>=0
    state=a['state'][valid]
    fc=a['forecast'][valid]
    close(fc[:,0],fc[:,5]+4*np.einsum('ijk,ik->ij',state[:,2:].reshape(-1,d,2),state[:,:2]))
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
        features(a,s)
        if cell[1:] == ('aligned','AB'):parity(a,s)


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
        print('Verified 160 runs and 160 diagnostic replays, 5120 branches and all decisions.')
