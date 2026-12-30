import run,sys,time
from run import *
from unittest.mock import patch
def audit(i):
    s=load(i);n=cfg(i)[1]
    assert set(s)==set('fire first origin label loss wrong cases t x y p'.split())
    assert s['loss'].shape==s['wrong'].shape==(5,NB,n)
    assert all(np.isfinite(v).all() for v in s.values())
    def verify(dest,**values):
        assert set(s)==set(values) and dest==path(i)
        for k,v in values.items():np.testing.assert_array_equal(v,s[k])
    with patch.object(np,'savez_compressed',verify):run.job(i)
    pulse=np.unpackbits(s['fire'],axis=0)
    # Local deadline recurrence by successive packets from the neighbor.
    for a in range(n):
        tt=np.flatnonzero(pulse[:,a])
        prior=np.r_[-1,tt]
        arrival=np.flatnonzero(pulse[:,(a+1)%n])+1
        nextmsg=np.r_[arrival,T+64][np.searchsorted(arrival,prior+32)]
        timeout=prior+64;timeout[0]=s['first'][a]-1
        expected=np.minimum(nextmsg,timeout)
        assert expected[-1]>=T
        np.testing.assert_array_equal(expected[:-1],tt)
    assert s['cases'].shape==(5,480,n//16,7,7)
    np.testing.assert_array_equal(s['origin'],times())
    assert np.all(abs(s['label'])==1)
    linear=s['cases'][4]
    np.testing.assert_allclose(linear[:,:,:6,1],.5*(linear[:,:,:6,2]-linear[:,:,:6,3]),atol=1e-12)
    np.testing.assert_allclose(linear[:,:,4:6,4],.5*(linear[:,:,4:6,5]-linear[:,:,4:6,6]),atol=1e-12)
    np.testing.assert_array_equal(linear[:,:,::2,1][:,:,:3],linear[:,:,1::2,1])
    print('Verified',i,flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(24)):audit(i)
