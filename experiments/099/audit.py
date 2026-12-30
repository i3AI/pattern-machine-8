import run
from score import *
from tempfile import TemporaryDirectory
def audit(i):
    z=load(i);k,o,d=config(i)
    x,f,eps=world(k,o,d)
    np.testing.assert_array_equal(x[z['t']][:,SITES],z['x'])
    np.testing.assert_array_equal(x[z['t']+1][:,SITES],z['y'])
    assert np.array_equal(f[z['t']],z['inputs'])
    pol=np.random.default_rng([89900+k,20]).choice([-1.,1.],2)
    for j in [0,2,4]:
        l,h=CUT[j:j+2]*64;t=np.arange(l+20,h-1)
        lag=np.where(x[t-2,14]==1,d,d-1)
        r=np.random.default_rng([89900+k,j]);r.choice([-1.,1.],(h-l+20,16))
        flips=np.where(r.random((h-l,2))<.1,-1,1)[20:-1]
        for extra in range(10):assert np.array_equal(x[t-lag-extra,16-lag],f[t,extra])
        wait=6 if (o==1)!=(j==2) else 2
        assert np.array_equal(x[t+1,0],x[t-lag-wait,16-lag]*pol[0]*flips[:,0])
        assert np.array_equal(x[t+1,6],x[t-2,4]*pol[1]*flips[:,1])
    with np.load(SOURCE) as g:
        for j,v in enumerate([np.unpackbits(g['text'][k][:8192])*2.-1,g['ink'][k,:8192].flatten()/127.5-1]):
            start=64*(192+256*(j^o))
            assert np.array_equal(x[start:start+4096].flatten(),v)
    dates=z['pick'][:,:,:,0]
    phase=(17*k+11)%79
    for m,b,u in zip(*np.where(dates>=0)):
        assert dates[m,b,u] in range(phase,b,79)[-8:]
    assert np.array_equal(dates>=0,z['pick'][:,:,:,1]>np.log(128))
    assert np.array_equal((dates>=0).sum(2),z['stats'][:,:,3])
    assert np.allclose(np.where(dates>=0,z['pick'][:,:,:,1],0).sum(2),z['stats'][:,:,0])
    assert (z['stats'][:,1:,2][z['stats'][:,:-1,3]==0]==0).all()
    assert (z['flip'][:,~ACTIVE]==0).all()
    orig=run.path
    try:
        with TemporaryDirectory() as tmp:
            run.path=lambda i:Path(tmp)/'test.npz'
            job(i)
            rerun=load(i)
            assert z.keys()==rerun.keys()
            for key in z:np.testing.assert_array_equal(z[key],rerun[key])
    finally:run.path=orig
    print('Verified',i,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(48)):audit(i)
