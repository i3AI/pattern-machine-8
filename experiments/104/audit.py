import run,sys,time
from run import *
from unittest.mock import patch
def audit(i):
    s=load(i);n=cfg(i)[1]
    assert set(s)==set('fire first plane loss wrong stats diag t x y p'.split())
    assert s['loss'].shape==s['wrong'].shape==(10,NB,n)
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
    # For every emitted event reconstruct its deadline and actual receipt.
    t=np.arange(T)
    counts=np.zeros((NB,6),int)
    for a in range(n):
        def end(j):
            return np.minimum.accumulate(np.where(pulse[:,j],t,T)[::-1])[::-1]
        mine=end(a)[:-1];arr=end((a+1)%n)[1:]+1
        releases=np.flatnonzero(pulse[:,a])
        for j,items in enumerate([arr[(arr<T)&(arr>mine)],mine[(mine<T)&(arr>mine)],
                 releases[releases<T-1]+1,arr[arr<T],releases,mine[(mine<T)&(arr<=mine)]]):
            counts[:,j]+=np.bincount(items//64,minlength=NB)
        # Last origin cannot have a successor within this lifetime.
        counts[-1,1]+=int(pulse[-1,a])
    stats=s['stats']
    for row in stats:np.testing.assert_array_equal(row[:,[0,3,5,6,7,8]],counts)
    assert np.all(stats[:,:,4]<=stats[:,:,3])
    np.testing.assert_array_equal(stats[5,:,1],stats[5,:,2])
    assert s['diag'].shape==(5,96,n,3)
    assert np.max(s['diag'][1,...,1])<1e-12
    print('Verified',i,flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(36)):audit(i)
