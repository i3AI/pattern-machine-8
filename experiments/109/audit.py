from run import *
def audit(i):
    before=load(i);after=simulate(i)
    assert set(before)==set(after)
    for key,v in after.items():
        np.testing.assert_array_equal(v,before[key])
    print(i,'exact',flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(24)):audit(i)
