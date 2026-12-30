"""Recompute every forecast via separate normal equations and wall-clock lookup."""
from run import *
import json


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=2e-8)


def fit(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])


def update(g,x,y):
    v=np.concatenate((x,y[...,None]),-1)
    return .8*g+v.swapaxes(-1,-2)@v


def history(a,width=4):
    return np.pad(a,((0,0),(width,0)))[:,np.arange(a.shape[1]+1)[:,None]+np.arange(width)]


def rebuild(s,c,n,values,times,links,mode):
    # Row zero of each padded history is the all-zero state.
    rng=np.random.default_rng([s,52,CASES.index(c),n,int(mode!='fast')])
    mask=~np.eye(n,dtype=bool)
    i=np.arange(n)
    first=np.where(mask)[1].reshape(n,-1)[i,rng.integers(n-1,size=n)]
    mask[i,first]=False
    second=np.where(mask)[1].reshape(n,-1)[i,rng.integers(n-2,size=n)]
    ranks=rng.integers(n-3,size=(n,T//64))
    p=np.column_stack([first,second,first])
    score=np.zeros((n,3))
    own=np.zeros((n,6,6))
    edge=np.zeros((n,3,10,10))
    mix=np.zeros((n,4,4))
    h=history(values)
    length=links.shape[1]*32
    out=np.zeros((n,length))
    alone=np.zeros_like(out)
    context=np.zeros((n,length,16)) if mode!='fast' else None
    j=i[:,None]
    if times is not None:
        stamp=np.full((n,length),T+1,int)
        count=np.zeros((n,T+1),int)
        for a,t in enumerate(times):
            stamp[a,:len(t)]=t
            count[a]=np.searchsorted(t,np.arange(T+1),side='right')
    for b in range(length//32):
        ix=b*32+np.arange(32)
        if b%2==0 and (mode!='fixed' or not b):
            if b:
                order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                for v in (p,score,edge):
                    v[:,:2]=v[j,order]
                    v[:,2]=0
            possible=~np.eye(n,dtype=bool)
            possible[j,p[:,:2]]=False
            p[:,2]=np.where(possible)[1].reshape(n,-1)[i,ranks[:,b//2]]
        # Only rows that have issued this batch are observations.
        valid=np.ones(n,bool) if times is None else stamp[:,b*32]<T
        assert np.array_equal(p[valid],links[valid,b])
        sensor=p[:,:,None]
        now=ix+1 if times is None else count[sensor,np.minimum(stamp[:,None,ix],T)]
        z=h[sensor,now]
        a=np.concatenate([np.ones((n,B,1)),h[:,ix+1]],2)
        if context is not None:context[:,ix]=np.concatenate([a[:,:,1:],z.transpose(0,2,1,3).reshape(n,32,-1)],2)
        inp=np.concatenate([np.broadcast_to(a[:,None],(n,3,32,5)),z],3)
        ids=[0,1,2,3,4,9]
        private=(a@fit(own))[...,0]
        delta=(inp@fit(edge)-a[:,None]@fit(edge[...,ids,:][...,ids]))[...,0]
        f=private+(delta.transpose(0,2,1)@fit(mix))[...,0]
        alone[:,ix]=private
        out[:,ix]=f
        y=values[:,ix+1]
        loss=(y-private)[:,None]
        score=(score*.95+np.mean(loss**2-(loss-delta)**2,axis=2))*.5
        own=update(own,a,y)
        edge=update(edge,inp,np.broadcast_to(y[:,None],delta.shape))
        mix=update(mix,delta.transpose(0,2,1),y-private)
    return out,alone,context


def replay(s,c,n):
    a=load(s,c,n)
    x,y,order=world(s,c,n)
    for v,k in zip([x,y,order],['raw','signal','order']):check(v,a[k])
    assert int(a['seed'])==s and len(np.unique(order))==n
    fast,alone,_=rebuild(s,c,n,x,None,a['fastlinks'],'fast')
    check(fast[:,::B],a['sample'][:,:,0])
    check(alone[:,::B],a['sample'][:,:,1])
    err=abs(fast-x[:,1:])
    mag=np.ones(n)
    sums=np.zeros(n)
    prev=np.zeros(n,int)
    times=[[] for _ in range(n)]
    for t in range(1,T):
        sums+=err[:,t-1]/mag.clip(min=.05)
        done=(sums>=8)|(t-prev>=16)
        mag=.98*mag+.02*err[:,t-1]
        for j in np.flatnonzero(done):times[j].append(t)
        prev[done]=t
        sums[done]=0
    messages=[]
    for mode in ['upper','fixed','regular']:
        timeset=times if mode!='regular' else [list(range(8,T,8))]*n
        length=a[mode].shape[1]*32
        val=np.zeros((n,length+1))
        counts=np.zeros((n,T),int)
        for j,row in enumerate(timeset):
            stop=np.array(row)
            start=np.r_[0,stop[:-1]]
            val[j,:len(row)]=np.add.reduceat(x[j,1:stop[-1]+1],start)/(stop-start)
            counts[j]=np.searchsorted(row,np.arange(T),side='right')
            if mode=='upper':
                check(val[j,:len(row)],a['means'][j,:len(row)])
                check(counts[j],a['events'][j])
        f,p,z=rebuild(s,c,n,val,timeset,a[mode],mode)
        key=dict(upper='unit',fixed='fixedpred',regular='regpred')[mode]
        for j,row in enumerate(timeset):check(f[j,:len(row)],a[key][j,:len(row)])
        def held(v,delay=0):
            zero=np.zeros_like(v[:,:1])
            return np.concatenate([zero,v],1)[np.arange(n)[:,None],(counts-delay).clip(min=0)]
        messages.append(held(f))
        if mode=='upper':
            messages.extend([held(p),held(z[:,:,7]),held(f,8)])
            direct=held(z)
    own=history(x[:,:T])[:,1:]
    long=history(x[:,:T],32)[:,1:]
    allmsg=[v[:,:,None] for v in messages]+[direct,long]
    pred=np.empty((n,T,len(METHODS)))
    pred[:,:,0]=fast
    pred[:,:,1]=alone
    for col,msg in enumerate(allmsg,2):
        d=5+msg.shape[-1]
        full=np.zeros((n,d+1,d+1))
        simple=np.zeros((n,6,6))
        for t in range(0,T,B):
            ix=slice(t,t+B)
            local=np.concatenate([np.ones((n,B,1)),own[:,ix]],2)
            inputs=np.concatenate([local,msg[:,ix]],2)
            pred[:,ix,col]=fast[:,ix]+(inputs@fit(full)-local@fit(simple))[...,0]
            residual=x[:,t+1:t+B+1]-fast[:,ix]
            simple=update(simple,local,residual)
            full=update(full,inputs,residual)
    check(pred[:,::B],a['sample'])
    check(pred[0],a['first'])
    for v,k in [(x,'obs'),(y,'clean')]:
        loss=(v[:,1:,None]-pred)**2
        check(loss.reshape(n,-1,B,len(METHODS)).sum(2),a[k])
    return a,pred,messages,direct,times


def examples(s,c,n):
    a,pred,msg,direct,times=replay(s,c,n)
    gain=a['obs'][:,:,0]-a['obs'][:,:,2]
    def at(i):return tuple(map(int,np.unravel_index(i,gain.shape)))
    samples=[]
    for j,b in [(0,48),(0,96),(0,151),(0,192),(0,287),at(gain.argmax()),at(gain.argmin())]:
        start=b*B
        ix=slice(start,start+B)
        peers=a['fastlinks'][j,b].astype(int).tolist()
        counts=a['events'][j,ix].astype(int)
        top=a['upper'][j,(counts-1)//32]
        samples.append(dict(j=j,t=start,peers=peers,raw=a['raw'][[j,*peers],start-31:start+B+1].tolist(),
                pred=pred[j,ix].T.tolist(),signal=a['signal'][j,start+1:start+B+1].tolist(),
                upper=top.tolist(),count=counts.tolist(),event=np.array(times[j])[counts-1].tolist(),
                msg=np.stack([v[j,ix] for v in msg]).tolist(),direct=direct[j,ix].tolist()))
    return samples


if __name__=='__main__':
    for s in SEEDS if len(sys.argv)==1 else [int(sys.argv[1])]:
        out={c+str(n):examples(s,c,n) for c in CASES for n in SIZES}
        (BASE/'examples'/f'{s}.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
        print(s,'verified',flush=True)
