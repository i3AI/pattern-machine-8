from run import *
import run
from tempfile import TemporaryDirectory
def audit(i):
    k,n=cfg(i);e=cuts(n);nb=int(e[-1]);K=n//2
    a=load(i);x,initial,s,given,perm,first=world(i)
    eq=np.testing.assert_array_equal
    assert all(np.isfinite(v).all() for v in a.values())
    assert a['loss'].shape==(9,nb,n) and a['wrong'].shape==a['loss'].shape
    eq(np.sort(abs(a['ports']),axis=2),np.tile(np.arange(1,K+1),(8,nb,1)))
    eq(a['ports'][6],np.tile(first,(nb,1)));eq(a['ports'][7],given)
    eq(a['ports'][0,0],first)
    for m in [0,1,2,5]:
        b=a['bids'][m if m<3 else 0]
        use=(b[:,:,2]+(0 if m==1 else b[:,:,4 if m==2 else 3]))>0
        cmd=np.where(use[:,:,None],b[:,:,:2],0)
        if m==5:cmd=cmd[np.arange(nb)[:,None],perm]
        cmd=cmd.reshape(nb,K)
        p=a['ports'][m];v=np.take_along_axis(p,s,1)
        eq(np.take_along_axis(p[1:],s[:-1],1),np.where(cmd!=0,cmd*v[:,np.arange(K)^1],v)[:-1])
    counts,ids=select(i,a['bids'][0])
    eq(ids,a['cases']);eq(counts,a['counts']);eq(np.bincount(ids[:,0],minlength=4),np.minimum(24,counts))
    assert counts.sum()==(e[1]-33)*3*(n//4)
    eq(a['fork'][:,:2,0],a['fork'][:,2:,0]);eq(a['probe'][:,:2,2:4],a['probe'][:,:2,4:])
    for j,(tag,t,l) in enumerate(ids):
        assert any(u<=t and t+32<v-1 for u,v in zip(e[:5:2],e[1::2]))
        pair=s[t,2*l:2*l+2]
        eq(pair,a['pair'][j])
        ticks=(t+1)*64+np.array([0,63,64,511,1536,2047]);site=(2*pair[0]+2)%n
        eq(x[ticks,site],a['probe'][j,:,0]);eq(x[ticks+1,site],a['probe'][j,:,1])
    for j in (0,2,4):
        ix=np.arange(e[j]*64+3,e[j+1]*64)
        pol=np.random.default_rng([93000+k,n,20]).choice([-1.,1.],n//4)
        need=(given[e[j],::2]-1)*2
        assert need[1]==4 and sum(need==np.arange(0,n,4))==1
        assert .08<np.mean(x[ix[:,None]-3,need]*pol!=x[ix,2::4])<.12
    eq(a['x'],x[a['t']][:,[2,1,6]]);eq(a['y'],x[a['t']+1][:,[2,1,6]])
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
