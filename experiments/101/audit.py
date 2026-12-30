import run
from run import *
from tempfile import TemporaryDirectory
def audit(i):
    a=load(i)
    k,n=cfg(i);K=n//2;edges=cuts(n);nb=edges[-1]
    x,initial,sched,given,rand,first=world(i)
    assert all(np.isfinite(v).all() for v in a.values())
    assert a['loss'].shape==(11,nb,n) and a['ports'].shape==(10,nb,K)
    eq=np.testing.assert_array_equal
    eq(np.sort(abs(a['ports']),2),np.tile(np.arange(1,K+1),(10,nb,1)))
    eq(a['ports'][8],given);eq(a['ports'][9],given)
    eq(a['ports'][6],np.tile(first,(nb,1)))
    eq(a['ports'][7],np.tile(np.arange(1,K+1),(nb,1)))
    eq(a['ports'][0,:edges[1]+1],a['ports'][5,:edges[1]+1])
    eq(a['ports'][5,edges[1]:],np.tile(a['ports'][0,edges[1]],(nb-edges[1],1)))
    eq(a['loss'][0,:edges[1]],a['loss'][5,:edges[1]])
    eq(a['stats'][4,:,3],a['stats'][0,:,3])
    for m in range(5):
        act=a['action'][m%4]
        if m==4:act=act.reshape(nb,-1,2)[np.arange(nb)[:,None],rand].reshape(nb,K)
        q=a['ports'][m]
        eq(q[0],first)
        before=np.take_along_axis(q,sched,axis=1)
        after=np.take_along_axis(q[1:],sched[:-1],axis=1)
        eq(after,np.where(act==0,before,act*before[:,np.arange(K)^1])[:-1])
        eq((act!=0).sum(1),2*a['stats'][m,:,3])
    for v in [0,2,4]:
        t=np.arange(64*edges[v]+3,64*edges[v+1])
        y=x[t,2::4]
        pol=np.random.default_rng([92000+k,n,20]).choice([-1.,1.],n//4)
        tx=(given[edges[v],::2]-1)*2
        assert tx[1]==4 and np.count_nonzero(tx==np.arange(0,n,4))==1
        assert .08<np.mean(x[t[:,None]-3,tx]*pol!=y)<.12
    with np.load(SOURCE) as f:
        for v,b in [(1,np.unpackbits(f['text'][k])*2.-1),(3,f['ink'][k].flatten()/127.5-1)]:
            eq(x[64*edges[v]:64*edges[v+1]].flatten(),b[:n*2048])
    eq(a['x'],x[a['t']][:,[2,1,6]])
    eq(a['y'],x[a['t']+1][:,[2,1,6]])
    changed=np.r_[False,a['stats'][0,:-1,3]>0]
    np.testing.assert_allclose(a['stats'][0,changed,4],(a['prev']-a['loss'][0])[changed].sum(1),atol=1.e-8)
    assert not a['prev'][~changed].any()
    orig=run.path
    try:
        with TemporaryDirectory() as tmp:
            run.path=lambda i:Path(tmp)/'test.npz'
            job(i);z=load(i)
            assert z.keys()==a.keys()
            for key in a:eq(a[key],z[key])
    finally:run.path=orig
    print('Verified',i,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(24)):audit(i)
