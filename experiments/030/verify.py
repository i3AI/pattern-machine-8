"""Regeneration, independent vectorized update ledger, and outcome checks."""
import json,sys
import numpy as np
from run import BASE,WORLDS,SEEDS,METHODS,N,B,world,predict,load
from score import summarize,intervals
import diagnose

same=np.testing.assert_array_equal

def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-11,atol=2e-11)


def design(values,width):
    # Fixed-length blocks ending at each observation, then symmetric outer products.
    h=np.lib.stride_tricks.sliding_window_view(np.pad(values,(width*8-1,0)),width*8)
    v=h.reshape(N,8,width).mean(2)[:,::-1]
    i,j=np.triu_indices(8)
    return np.column_stack((np.ones(N),v,v[:,i]*v[:,j]*np.sqrt(1+(i!=j))))


def ledger(z,err,denom=None):
    # Recover pre-forecast weights directly as the prefix sum of resolved increments.
    if denom is None:denom=1+(z*z).sum(1)
    w=(z*(.16*err/denom)[:,None]).cumsum(0)
    pred=np.r_[0.,(w[:-1]*z[1:]).sum(1)].clip(-2,2)
    return pred,w[[B-1,N-1]]


def check(seed,k):
    a=load(seed,k)
    for field,val in world(seed,k).items():same(val,a[field])
    x=a['x']
    p=a['pred']
    assert p.shape==(N,len(METHODS)) and np.isfinite(p).all() and len(x)==N+1
    for field,val in predict(x).items():same(val,a[field])
    with np.load(diagnose.file(seed,k)) as f:z=f['pred']
    assert z.shape==(N,5) and np.isfinite(z).all()
    same(z,diagnose.replay(x))
    same(z[:,0],p[:,2])
    same(p[:,8],x[:-1])
    same(p[:,9],0.)
    close(p[:,4],p[:,0]+np.r_[0.,p[:-1,1]-p[:-1,0]])
    close(z[:,4],p[:,0]+np.r_[0.,p[:-1,2]-p[:-1,0]])
    same(p[:B+1,6:8],p[:B+1,1:3])
    # Change all future samples. No forecast may read the next value.
    t=[B-1,B,2*B-1,2*B,N-2][seed%5]
    changed=x.copy()
    changed[t+1:]=-changed[t+1:]+.25
    same(p[:t+1],predict(changed)['pred'][:t+1])
    same(z[:t+1],diagnose.replay(changed)[:t+1])
    if k=='Store':
        same(a['release'],np.diff(a['clean'])<0)
    else:assert not a['release'].any()
    # The tap input for the candidate is the actual observed prediction error.
    e=x[:-1]-np.r_[0.,p[:-1,0]]
    r=design(x[:-1],1)
    u=design(x[:-1],4)
    close(ledger(r,x[1:]-p[:,0])[0],p[:,0])
    close(ledger(np.column_stack([r,u]),x[1:]-p[:,5])[0],p[:,5])
    for j,features in enumerate([design(e,4),u,design(e,1)],1):
        pred,w=ledger(features,x[1:]-p[:,j])
        close(p[:,0]+pred,p[:,j])
        if j<3:
            close(w,a['weights'][:,j-1])
            close(p[B:,0]+(features[B:]@w[0]).clip(-2,2),p[B:,5+j])
    joint=1+(r*r).sum(1)+(u*u).sum(1)
    for j in range(4):
        den=joint if j&2 else None
        top=ledger(u,x[1:]-z[:,j],den)[0]
        low=ledger(r,x[1:]-z[:,j] if j&1 else x[1:]-(z[:,j]-top),den)[0]
        close(top+low,z[:,j])
    # New masks and direct error sums on every registered window.
    row=seed-SEEDS[0]
    time=np.arange(N)
    m={'All':time>=0,'A settled':(time<B)&(time>=B-2048),
       'B entry':(time>=B)&(time<B+128),'B settled':(time>=2*B-2048)&(time<2*B),
       'Return':(time>=2*B)&(time<2*B+128),'Final':time>=N-2048}
    if k=='Store':
        m['Release']=np.diff(a['clean'])<0
        m['Ordinary']=~m['Release']
    for doc,v in [(main,p),(extra,np.column_stack([p[:,0],z]))]:
        table=doc[k]['rows'][row]
        assert table.keys()==m.keys()
        for label,mask in m.items():
            obs=x[1:][mask]
            assert table[label]['n']==len(obs)
            close([np.mean(np.square(obs-col[mask])) for col in v.T],table[label]['mse'])


if __name__=='__main__':
    main=json.loads((BASE/'summary.json').read_text())
    extra=json.loads((BASE/'diagnostic.json').read_text())
    if len(sys.argv)>1:
        for name in WORLDS:check(int(sys.argv[1]),name)
        print(sys.argv[1],flush=True)
    else:
        for d in ['runs','diagnostics']:assert len(list((BASE/d).glob('*.npz')))==60
        for k in WORLDS:
            assert summarize(k)==main[k] and diagnose.summarize(k)==extra[k]
            for w,v in main[k]['windows'].items():
                z=np.array([row[w]['mse'] for row in main[k]['rows']])
                gain=(z[:,[0]]-z)/z[:,[0]]
                close(gain.mean(0),v['saved'])
                close(((z[:,[8]]-z)/z[:,[8]]).mean(0),v['copy'])
                if w=='All':
                    for j in (1,2):
                        d=main[k]['verdict'][METHODS[j]]
                        assert d['failed']==[s for s,q in zip(SEEDS,gain[:,j]) if q<=0]
                        samples=np.random.default_rng(830).choice(20,(20000,20))
                        for method,bounds in d['diffs'].items():
                            y=gain[:,j]-gain[:,METHODS.index(method)]
                            close([y.mean(),*np.percentile(y[samples].mean(1),[2.5,97.5])],bounds)
        print('Verified 60 main runs and replays, all windows and seed summaries.')
