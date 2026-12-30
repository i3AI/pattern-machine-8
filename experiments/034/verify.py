"""Independent replay using matrix solves, with separate outcome and probe accounting."""
import json
import numpy as np
from run import BASE,SEEDS,CASES,world,reference,load,N,F,R
from score import aggregate,measure

peak=0.
def close(a,b):
    global peak
    diff=np.max(np.abs(a-b))
    assert diff<1.e-6,diff
    peak=max(peak,float(diff))


def records():
    results=json.loads((BASE/'summary.json').read_text())
    rows={k:[] for k in CASES}
    batch=[]
    assert len(list((BASE/'runs').glob('*.npz')))==40
    for s in SEEDS:
        twins=[]
        for k in CASES:
            a=load(s,k)
            twins.append(a)
            for name,v in world(s,k).items():np.testing.assert_array_equal(a[name],v)
            assert (np.sort(a['schedule'].reshape(-1,32))==np.arange(32)//8).all()
            assert a['schedule'][F]==1
            q,w=reference(a)
            assert np.array_equal(q,a['pred'][:,:,6:8]) and np.array_equal(w,a['reference'])
            row=measure(a)
            ix=np.where(np.diff(a['z'][R-1024:R].astype(int),axis=1).ravel()!=0)[0]+R-1024
            assert row['Disagree']['n']==len(ix)
            loss=((a['pred'][ix,2,:,0].astype(float)-a['y'][ix,0,None])**2).sum(0)
            close(1-loss/loss[5],row['Disagree']['saved'][3])
            for g,d in enumerate([2,0]):
                y=a['y'][R-1024:R,4*d:4*d+4]
                la=((a['pred'][R-1024:R,g+1].astype(float)-y[:,None])**2).sum((0,2))
                close(1-la/la[5],row['Changed']['saved'][1+g])
            rows[k].append(row)
            if s==83400:
                b=a['y'].copy()
                b[F,0:4]=27
                b[F+1:]=0
                test,_=reference({**a,'y':b})
                assert np.array_equal(q[:F],test[:F]) and np.array_equal(q[F,[0,2]],test[F,[0,2]])
            batch.append(a)
        left,right=twins
        for k in ['x','b','v','noise','schedule','init','isolated']:
            assert np.array_equal(left[k],right[k])
        for k in ['pred','y','code','z','labels']:
            assert np.array_equal(left[k][:F],right[k][:F])
        assert np.array_equal(left['y'][:F+1,0],right['y'][:F+1,0])
        assert np.array_equal(left['y'][F+1:,1:],right['y'][F+1:,1:])
        assert np.array_equal(left['y'][R:],right['y'][R:])
        assert (np.flatnonzero((left['labels']!=right['labels']).any(0))==[0]).all()
        assert (left['labels'][F:R,0]==0).all() and (right['labels'][F:R,0]==1).all()
    for k in CASES:
        assert aggregate(rows[k])==results[k]
        scores=np.array([r['Disagree']['saved'][3] for r in rows[k]])
        rng=np.random.default_rng(834)
        delta=scores[:,0]-scores[:,-1]
        bs=delta[rng.choice(20,(20000,20))].mean(1)
        close(np.quantile(bs,[.025,.975]),results[k]['contrast']['A1 vs Swap'][1:])
    print('40 paired records regenerated and summaries checked',flush=True)
    return batch


def mask_test():
    from run import simulate
    a=[world(83400,k) for k in CASES]
    # Compare with the archived pair after changing recipients and future outcomes.
    for r in a:
        r['y'][F,:4]=33
        r['y'][F+1:]=0
        r['labels'][:]=0
    test=simulate(a)
    for j,case in enumerate(CASES):
        p=load(83400,case)['pred']
        for k in [0,1,2,3,5,8]:
            close(test['pred'][j,:F,:,k],p[:F,:,k])
            close(test['pred'][j,F,[0,2],k],p[F,[0,2],k])
    print('Masked recipient, labels and future outcomes checked',flush=True)


def replay(batch):
    def data(k):return np.stack([a[k] for a in batch])
    n=len(batch)
    I=np.arange(n)
    i=I[:,None]
    x=data('x').reshape(n,N,3,4,2)
    y=data('y').reshape(n,N,3,4)
    w=data('init').reshape(n,3,4,2,2)
    global_w=w[...,0,:].copy()
    grouped=global_w.copy()
    flat=np.zeros_like(w)
    base=np.zeros_like(grouped)
    route=np.zeros((n,4,4,2,8))
    labels=data('labels').reshape(n,N,3,4)
    schedule=data('schedule')
    pred=data('pred')
    code=data('code')
    saved=data('state')
    last=np.zeros((n,3,2))
    def inner(a,b):return (a*b).sum(-1)
    def fit(bank,j,feature,error,rate=.16):
        view=bank.reshape(n,bank.shape[1],4,-1)
        z=feature.reshape(n,4,-1)
        view[I,j]=np.clip(view[I,j]+rate*error[...,None]*z/(1+inner(z,z)[...,None]),-2,2)
    def solve(h,r):
        tr=h.swapaxes(-1,-2)
        return np.linalg.solve(tr@h+.25*np.eye(2),tr@r[...,None])[...,0].clip(-2,2)
    def compare(t):
        close(np.column_stack([a.reshape(n,-1) for a in (base,w,grouped,flat)]),saved[:,t//1024])
    for t in range(N):
        if t%1024==0:compare(t)
        if t==4096:old=w[:,0].copy(),base[:,0].copy()
        f=x[:,t]
        u=inner(base,f)
        residual=y[:,t]-u
        h=(w@f[...,None])[...,0]
        pooled=solve(h,residual)
        if t==F:
            isolated=solve(h[:,0,:1],residual[:,0,:1])
            close(u[:,2]+inner(h[:,2],isolated[:,None]),data('isolated'))
        close(pooled,code[:,t])
        d=schedule[:,t]
        a=np.column_stack((np.take([0,1,1,2],d),np.zeros(n,int),np.full(n,2)))
        b=np.column_stack((np.take([1,0,2,1],d),np.full(n,2),np.zeros(n,int)))
        donor=pooled[i,a]
        local=u[i,b]
        live=local+inner(h[i,b],donor[:,:,None])
        frozen=live.copy()
        if t>=4096:
            reader=(old[0]@f[:,0,:,:,None])[...,0]
            frozen=np.where((b==0)[...,None],inner(old[1],f[:,0])[:,None]+inner(reader[:,None],donor[:,:,None]),live)
        swapped=live.copy()
        alt=(w[I^1,0,0]@f[:,0,0,:,None])[:,:,0]
        swapped[:,:,0]=np.where(b==0,local[:,:,0]+inner(alt[:,None],donor),live[:,:,0])
        stale=local+inner(h[i,b],last[i,a,None])
        messages=f*residual[...,None]
        mix=.5*messages.sum(2)
        sk=local+inner((flat[i,b]@f[i,b,...,None])[...,0],mix[i,a,None])
        known=labels[:,t]
        mask=known[i,b][...,None]==known[i,a][:,:,None,:]
        v=inner(grouped,f)
        z=v[i,a][:,:,None,:]*mask
        given=(inner(z,residual[i,a][:,:,None,:])/(.25+inner(z,z))).clip(-2,2)
        grp=local+v[i,b]*given
        g=inner(global_w,f)
        scalar=(inner(g,residual)/(.25+inner(g,g))).clip(-2,2)
        glob=local+g[i,b]*scalar[i,a,None]
        msg=messages.reshape(n,3,8)
        feed=msg[i,a].copy()
        mid=(route[:,[0,3]]@feed[:,1:,None,:,None])[...,0]
        feed[:,1:]=.5*mid.reshape(n,2,8)
        path=np.column_stack((d,np.full(n,2),np.full(n,1)))
        relay=local+inner((route[i,path]@feed[:,:,None,:,None])[...,0],f[i,b])
        choices=np.stack([live,frozen,stale,sk,grp,local,glob,relay,swapped],axis=2)
        close(choices,pred[:,t])
        src,dst=a[:,0],b[:,0]
        err=y[I,t,dst,None,:]-choices[:,0]
        feature=f[I,dst]
        fit(w,dst,pooled[I,src,None,:,None]*feature[:,:,None,:],err[:,0])
        fit(flat,dst,mix[I,src,None,:,None]*feature[:,:,None,:],err[:,3])
        fit(grouped,dst,given[:,0,:,None]*feature,err[:,4])
        fit(global_w,dst,scalar[I,src,None,None]*feature,err[:,6])
        fit(route,d,feature[:,:,:,None]*msg[I,src,None,None,:],err[:,7])
        for j in [src,dst]:fit(base,j,f[I,j],residual[I,j],.02)
        last=pooled
    compare(N)
    print('All predictions, codes and learned checkpoints verified. Maximum absolute difference',peak)


if __name__=='__main__':
    mask_test()
    replay(records())
