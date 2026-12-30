from run import *
for i in map(int,sys.argv[1:]):
    saved=load(i);fresh=simulate(i)
    assert set(saved)==set(fresh)
    for k in saved:np.testing.assert_array_equal(saved[k],fresh[k],err_msg=k)
    print(i,"exact",flush=True)
