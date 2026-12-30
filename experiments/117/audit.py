from run import *
def replay(i):
    a=load(i);b=simulate(i)
    assert set(a)==set(b)
    for key in a:np.testing.assert_array_equal(a[key],b[key])
    print(i,'exact',flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(36)):replay(i)
