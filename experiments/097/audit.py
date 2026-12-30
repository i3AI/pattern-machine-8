import tempfile
import run
from run import *
def one(i):
    orig=load(i)
    k,o=divmod(i,2)
    assert np.array_equal(orig['x'],world(k,o)[orig['t']][:,SITES])
    assert np.array_equal(orig['y'],world(k,o)[orig['t']+1][:,SITES])
    p=run.path
    try:
        with tempfile.TemporaryDirectory() as d:
            run.path=lambda i:Path(d)/'job.npz'
            job(i)
            new=load(i)
            assert set(orig)==set(new)
            for key in new:assert np.array_equal(orig[key],new[key]),key
    finally:run.path=p
    # Every decision must use an earlier sample still present. Check switches, timestamps and threshold.
    taken=orig['pick'][:,:,:,0];u=orig['pick'][:,:,:,1]
    assert np.array_equal(taken>=0,u>np.log(128))
    assert np.array_equal((taken>=0).sum(2),orig['stats'][:,:,6])
    phase=(k*17+11)%79
    for m,b,h in zip(*np.where(taken>=0)):
        assert taken[m,b,h] in range(phase,b,79)[-8:]
    a=orig['stats'][0]
    assert np.allclose(np.where(taken[0]>=0,u[0],0).sum(1),a[:,3])
    assert np.all(a[1:,1][a[:-1,6]==0]==0)
    assert np.allclose(a[a[:,6]==1,4],a[a[:,6]==1,5])
    assert np.all(orig['loss']>=0)
    print('Verified',i,flush=True)
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==24
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(24)):one(i)
