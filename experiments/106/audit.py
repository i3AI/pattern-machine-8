from run import *
def audit(i):
    original=load(i)
    assert set(original)=={'fire','first','times','spec','label','loss','wrong','cases','maps','t','x','y','p'}
    replay=simulate(i)
    for key,array in original.items():
        assert np.isfinite(array).all(),key
        np.testing.assert_array_equal(array,replay[key])
    print('Verified job',i,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(24)):audit(i)
