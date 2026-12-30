import run
from score import *
from tempfile import TemporaryDirectory
def audit(i):
    r=load(i)
    k,o=divmod(i,2)
    x,raw,pol=world(k,o)
    np.testing.assert_array_equal(x[r['t']][:,SITES],r['x'])
    np.testing.assert_array_equal(x[r['t']+1][:,SITES],r['y'])
    # Reconstruct the two endpoint streams directly from causal observations.
    for j,(l,h) in enumerate(zip(CUT*B,CUT[1:]*B)):
        t=np.arange(l+8,h-1)
        a=x[t-5,11];b=x[t-2,14]
        u=np.where(a==(-1 if j==3 or (j in (0,4) and o==0) or (j==1 and o==1) else 1),x[t-8,8],x[t-7,9])
        source=np.where(b==(-1 if j==3 or (j in (0,4) and o==1) or (j==1 and o==0) else 1),u,x[t-3,13])
        rng=np.random.default_rng([89800+k,j])
        rng.choice([-1.,1.],(h-l+8,16))
        flips=np.where(rng.random((h-l,2))<.1,-1,1)[8:-1]
        np.testing.assert_array_equal(x[t+1,0],pol[0]*source*flips[:,0])
        np.testing.assert_array_equal(x[t+1,6],pol[1]*x[t-2,4]*flips[:,1])
    path0=run.path
    try:
        with TemporaryDirectory() as d:
            run.path=lambda i:Path(d)/'new.npz'
            job(i)
            a=load(i)
            assert a.keys()==r.keys()
            for key in r:np.testing.assert_array_equal(r[key],a[key])
    finally:run.path=path0
    f=read(i);a=fork(i)
    assert f.keys()==a.keys()
    for key in a:np.testing.assert_array_equal(f[key],a[key])
    assert np.array_equal(r['dates'],list(range((17*k+11)%79,576,79))+[576])
    prior=np.full((5,16),len(r['dates'])-1)
    for step in range(8):
        s=f['score'][step]
        prior=np.where(s.max(0)>np.log(128),s.argmax(0),prior)
        assert np.array_equal(f['choice'][step],prior)
    assert np.all((f['p'][0,:64]-r['far'][0,:64])**2<1e-16)
    y=x[A+1:E+1,0]
    for t in range(512,2047,64):
        sl=slice(t,min(t+64,2047));err=y[sl]-f['p'][13,sl]
        assert abs(err.sum())<1e-7 and np.max(abs(f['whole'][:,sl]@err))<1e-7
    print('Replayed',i,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(48)):audit(i)
