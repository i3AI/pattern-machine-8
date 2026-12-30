"""Independent state transitions, factual prequential fits and action contrasts."""
from run import *
import json


def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)


def physical(a,c):
    start=np.vstack([np.zeros(P),a['trace'][:-1,:,-1]])
    u=A[:,a['line']].T*a['polarity'][:,None]
    v=np.broadcast_to(start[:,:,None],(D,P,9)).copy()
    d=a['external'][0,:T].reshape(D,8).clip(-1,1)
    columns=[]
    for j in range(8):
        act=u[:,None] if j>=3 else 0.
        if c=='Store':
            v=.84*v+.30*act+.10*d[:,j,None,None]+a['noise'][:,j,None,None]
        else:
            count=np.rint((1+v)*6)
            prob=.5-.045*(count-6)+.08*d[:,j,None,None]+.32*act
            count+=2*(a['noise'][:,j,None,None]<prob)-1
            v=(count.clip(0,12)-6)/6
        columns.append(v)
    paths=np.stack(columns,3)
    check(paths.mean(3),a['outcomes'])
    check(paths[np.arange(D)[:,None],np.arange(P),a['choice']],a['trace'])
    assert np.all(np.ptp(paths[:,:,:,:3],axis=2)==0)
    return paths


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])


def update(g,x,y):
    b=np.concatenate([x,y[...,None]],-1)
    return .8*g+b.swapaxes(-1,-2)@b


def histories(x):
    return np.pad(x,((0,0),(3,0)))[:,np.arange(x.shape[1]-1)[:,None]+np.arange(4)]


def replay(a,c,slow):
    s=int(a['seed'])
    t=D if slow else T
    # First twelve rows replay the whole Slow population. Add a controlled
    # unit per remaining policy, each reading streams from its own path.
    x=np.concatenate([streams(a,p)[int(slow)] for p in range(P)])
    h=histories(x)
    idx=np.r_[0:12,12:P*12:12]
    m=len(idx)
    own=idx%12
    rows=np.arange(m)[:,None]
    addr=idx[:,None]//12*12
    controls=np.r_[0,12:m]
    frozen=np.zeros(m,bool)
    frozen[controls[2]]=slow
    first,ranks=draw(s,c,int(slow))
    peers=np.column_stack([first[own],own])
    score=np.zeros((m,3))
    local=np.zeros((m,6,6))
    joint=np.zeros((m,3,10,10))
    mix=np.zeros((m,4,4))
    result=np.zeros((m,t))
    private=np.zeros_like(result)
    ties=[]
    for b in range(t//32):
        if b%2==0:
            if b:
                order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                # A zero-valued motor gives an exact theoretical tie.
                # Replay the stored order only for numerically tied scores.
                chosen=np.concatenate([a['upper' if slow else 'fast'][:,b],a['slowlinks' if slow else 'fastlinks'][b*(32 if slow else 4),1:]],0)
                for k in np.where((peers[rows,order]!=chosen[:,:2]).any(1)&~frozen)[0]:
                    expected=[int(np.flatnonzero(peers[k]==v)[0]) for v in chosen[k,:2]]
                    diff=max(abs(score[k,order[k]]-score[k,expected]))
                    assert diff<1e-12,(s,c,k,b,score[k],diff)
                    ties.append(float(diff))
                    order[k]=expected
                for v in (peers,score,joint):
                    keep=v[rows,order]
                    v[~frozen,:2]=keep[~frozen]
                    v[~frozen,2]=0
            avail=np.ones((m,12),bool)
            avail[np.arange(m),own]=False
            avail[rows,peers[:,:2]]=False
            trial=np.where(avail)[1].reshape(m,-1)[np.arange(m),ranks[own,b//2]]
            take=~frozen if b else np.ones(m,bool)
            peers[take,2]=trial[take]
        check(peers[:12],a['upper' if slow else 'fast'][:,b])
        ix=np.arange(32*b,32*b+32)
        step=1 if slow else 8
        origin=ix[::step]//step
        links=a['slowlinks' if slow else 'fastlinks'][origin]
        assert (links==peers[controls]).all(),(b,links[0],peers[controls])
        data=np.concatenate([np.ones((m,32,1)),h[idx[:,None],ix]],2)
        ext=h[(addr+peers)[:,:,None],ix]
        combined=np.concatenate([np.broadcast_to(data[:,None],(m,3,32,5)),ext],3)
        w=solve(joint)
        ids=[0,1,2,3,4,9]
        main=(data@solve(local))[...,0]
        residual=(combined@w-data[:,None]@solve(joint[...,ids,:][...,ids]))[...,0]
        alpha=solve(mix)
        forecast=main+(residual.swapaxes(1,2)@alpha)[...,0]
        private[:,ix]=main
        result[:,ix]=forecast
        # A one-unit increase to any current command affects one newest
        # coordinate of one connected edge. Evaluate every alternative.
        for p in ([0,2,3] if slow else [1]):
            k=controls[p]
            grad=np.zeros(12)
            grad[peers[k]]=w[k,:,8,0]*alpha[k,:,0]
            delta=A[None]-A[a['choice'][origin,p]][:,None]
            expected=forecast[k,::step,None]+delta@grad[8:]
            check(expected,a['pred'][origin,p])
        y=x[idx[:,None],ix+1]
        loss=y-main
        score=.5*(.95*score+np.mean(loss[:,None]**2-(loss[:,None]-residual)**2,2))
        local=update(local,data,y)
        joint=update(joint,combined,np.broadcast_to(y[:,None],residual.shape))
        mix=update(mix,residual.swapaxes(1,2),loss)
    return result[:8],private[:8],ties


def audit(s,c):
    a=load(s,c)
    assert int(a['seed'])==s
    for k,v in config(s,c).items():check(a[k],v)
    paths=physical(a,c)
    action=a['choice'].astype(int)
    x,y=streams(a,4)
    simple=np.zeros((10,10))
    own=histories(y[:1])[0]
    for j in range(0,D,32):
        w=solve(simple)[:,0]
        start=np.column_stack([np.ones(32),own[j:j+32]])
        check((start@w[:5])[:,None]+A@w[5:],a['pred'][j:j+32,4])
        simple=update(simple,np.column_stack([start,A[action[j:j+32,4]]]),y[0,j+1:j+33])
    for p in range(P):
        cost=(a['goal'][:,None]-a['pred'][:,p])**2
        order=a['order']
        opt=np.take_along_axis(cost,order,axis=1).argmin(1)
        choice=order[np.arange(D),opt]
        if p==3:choice=np.array([0,5,6,7,8,1,2,3,4])[choice]
        choice[a['reserve']]=order[a['reserve'],0]
        if p==5:choice=order[:,0]
        if p==6:choice=np.zeros(D)
        assert np.array_equal(choice,action[:,p])
    upper,_,slowties=replay(a,c,True)
    check(upper,a['feedback'])
    fast,alone,fastties=replay(a,c,False)
    x,_=streams(a,0)
    h=histories(x[:8])
    samples=np.concatenate([np.ones((8,T,1)),h,np.repeat(upper,8,axis=1)[:,:,None]],2)
    base=np.zeros((8,6,6))
    full=np.zeros((8,7,7))
    adjusted=np.zeros_like(fast)
    for j in range(0,T,32):
        sl=slice(j,j+32)
        inputs=samples[:,sl]
        err=x[:8,j+1:j+33]-fast[:,sl]
        adjusted[:,sl]=fast[:,sl]+(inputs@solve(full)-inputs[:,:,:5]@solve(base))[...,0]
        base=update(base,inputs[:,:,:5],err)
        full=update(full,inputs,err)
    pred=np.stack([alone,fast,adjusted],2)
    check(pred[:,::8],a['sample'])
    check(((pred-x[:8,1:,None])**2).reshape(8,D,8,3).sum(2),a['cost'])
    return a,paths,pred,slowties+fastties


def examples(s,c):
    a,paths,pred,ties=audit(s,c)
    cost=(a['outcomes'][:,0]-a['goal'][:,None])**2
    loss=cost[np.arange(D),a['choice'][:,0]]
    selected=[128,1000,1024,1780,2048,3000,int((cost[:,0]-loss).argmax()),int((loss-cost.min(1)).argmax())]
    out=[]
    for j in selected:
        records=[]
        for p,k in enumerate(METHODS):
            x,y=streams(a,p)
            x=x if p==1 else y
            t=8*j if p==1 else j
            peers=a['fastlinks' if p==1 else 'slowlinks'][j,p].tolist()
            if p==4:peers=list(range(8,12))
            if p>=5:peers=[]
            inputs=x[[0,*peers],t-3:t+1].tolist() if t>=3 else np.pad(x[[0,*peers],:t+1],((0,0),(3-t,0))).tolist()
            records.append(dict(start=float(a['trace'][j-1,p,-1]) if j else 0.,peers=peers,inputs=inputs,
                                pred=a['pred'][j,p].tolist() if p<5 else [],choice=int(a['choice'][j,p]),
                                paths=paths[j,p].tolist(),means=a['outcomes'][j,p].tolist()))
        out.append(dict(j=j,goal=a['goal'][j],line=int(a['line'][j]),sign=int(a['polarity'][j]),reserve=bool(a['reserve'][j]),
                        policies=records,forecast=pred[0,j*8:j*8+8].tolist()))
    return dict(examples=out,ties=len(ties),maxdiff=max(ties,default=0.))


if __name__=='__main__':
    for s in SEEDS if len(sys.argv)==1 else [int(sys.argv[1])]:
        result={c:examples(s,c) for c in CASES}
        (BASE/'examples'/f'{s}.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
        print(s,'checked',flush=True)
