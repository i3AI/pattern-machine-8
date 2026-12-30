import run
from run import *
from tempfile import TemporaryDirectory
from itertools import product
def audit(i):
    a=load(i)
    k,o,d=config(i)
    x,pol=world(k,o,d)
    assert a['loss'].shape==(9,2432,16) and a['wrong'].shape==(9,2432,2)
    assert all(np.isfinite(t).all() for t in a.values())
    assert np.array_equal(a['pol'],pol)
    assert len(a['u'])==256*(o+1) and len(a['t'])==40
    assert np.all(a['u']%64>=d+2)
    for j in (0,2,4):
        t=np.arange(CUT[j]*64+d+2,CUT[j+1]*64-1)
        simultaneous=j==2 if not o else j!=2
        b=x[t-(d+2 if simultaneous else 2),14]>0
        y=np.where(b,x[t-d-2,16-d],x[t-d-2 if simultaneous else t-d-1,17-d])
        for v,site,s in [(pol[0],0,y),(pol[1],6,x[t-2,4])]:
            assert .09<np.mean(x[t+1,site]!=v*s)<.11
    with np.load(SOURCE) as g:
        for j,v in enumerate([np.unpackbits(g['text'][k][:8192])*2.-1,g['ink'][k,:8192].flatten()/127.5-1]):
            start=64*(768+832*(j^o))
            assert np.array_equal(x[start:start+4096].flatten(),v)
    np.testing.assert_equal(a['source'],x[(a['u']-d-2)[:,None],[16-d,17-d,14]])
    np.testing.assert_equal(a['observed'],x[a['u']+1,0])
    np.testing.assert_equal(a['local'],x[a['u'],0])
    # No chosen context has an additive-control interaction.
    xx,yy,cc=np.array(list(product([-1,1],repeat=3))).T
    for v in (xx*cc,yy*cc):
        np.testing.assert_allclose(a['table'][[1,6,7,8]]@v,0,atol=2e-12)
    np.testing.assert_allclose(a['ledger'][:,:,:3].sum(2),1,atol=1e-10)
    assert (a['ledger']>=0).all() and (a['ledger'][:,:,3]<=a['ledger'][:,:,1]+1e-12).all()
    orig=run.path
    try:
        with TemporaryDirectory() as tmp:
            run.path=lambda i:Path(tmp)/'test.npz'
            job(i)
            rerun=load(i)
            assert a.keys()==rerun.keys()
            for key in a:np.testing.assert_array_equal(a[key],rerun[key])
    finally:run.path=orig
    print('Verified',i,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(48)):audit(i)
